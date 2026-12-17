"""Training objectives: legacy two-pass losses and Sprint-DRV single-pass training."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from mariana import memory
from mariana.cli import cfg_from_args, cmd_train, parse_args
from mariana.config import Config
from mariana.data import build_dataset
from mariana.device import Amp
from mariana.model import MarianaLM
from mariana.train import (
    AUTO_COMPILE_MIN_STEPS,
    auto_compile,
    compile_fast_objective,
    corrupt_batch,
    evaluate,
    hybrid_losses,
    make_block_mask,
    make_causal_mask,
    save_checkpoint,
    train as train_model,
    train_step,
    _fit_training_batch,
)


def tiny_cfg(fast: bool = True) -> Config:
    return Config(
        ctx_len=32,
        dim=64,
        n_heads=4,
        n_pre=1,
        n_core=1,
        n_post=1,
        max_loops=2,
        block_size=8,
        mlp_mult=2,
        fast_train=fast,
    )


def test_the_default_test_suite_does_not_initialize_cuda():
    if os.environ.get("MARIANA_TEST_CUDA") == "1":
        pytest.skip("CUDA parity tests are opted in")
    assert not torch.cuda.is_available()


def test_training_preflight_stops_before_an_impossible_allocation(monkeypatch):
    from types import SimpleNamespace

    args = SimpleNamespace(batch=100_000, grad_accum=1)
    monkeypatch.setattr("mariana.train.memory.snapshot",
                        lambda: {"available": 64 * memory.MIB,
                                 "source": "/proc/meminfo"})
    monkeypatch.delenv("MARIANA_ALLOW_LOW_MEMORY", raising=False)
    with pytest.raises(memory.MemoryPressureError, match="MARIANA_ALLOW_LOW_MEMORY"):
        _fit_training_batch(tiny_cfg(), args, torch.device("cpu"), 100_000)


def test_training_preflight_reduces_the_batch_to_fit(monkeypatch):
    from types import SimpleNamespace

    args = SimpleNamespace(batch=100_000, grad_accum=1)
    monkeypatch.setattr("mariana.train.memory.snapshot",
                        lambda: {"available": 1_024 * memory.MIB,
                                 "source": "/proc/meminfo"})
    monkeypatch.delenv("MARIANA_ALLOW_LOW_MEMORY", raising=False)
    _fit_training_batch(tiny_cfg(), args, torch.device("cpu"), 1_000)
    assert args.batch < 100_000
    assert args.grad_accum >= 1


class CountingLM(MarianaLM):
    def __init__(self, cfg: Config):
        super().__init__(cfg)
        self.forward_calls = 0

    def forward(self, *args, **kwargs):
        self.forward_calls += 1
        return super().forward(*args, **kwargs)


def make_batch(model, cfg):
    x = torch.randint(0, 256, (3, cfg.ctx_len + 1))
    batch = corrupt_batch(x, cfg)
    causal = make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0)
    return x, batch, causal


def test_fast_uses_one_forward_and_backpropagates():
    cfg = tiny_cfg(fast=True)
    model = CountingLM(cfg)
    _, batch, causal = make_batch(model, cfg)
    inputs, targets, originals, times, region, mask, flex = batch
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, cfg.max_loops,
    )
    assert model.forward_calls == 1
    assert float(losses["align"].detach()) == 0.0
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert model.tok_emb.weight.grad is not None


def test_fixed_shape_losses_match_selected_reference():
    cfg = tiny_cfg(fast=False)  # guarantee a non-empty draft for the reference
    model = MarianaLM(cfg).eval()
    _, batch, causal = make_batch(model, cfg)
    cfg.fast_train = True
    inputs, targets, originals, times, region, mask, flex = batch
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, cfg.max_loops,
    )
    with torch.no_grad():
        logits, verify, extras = model(
            inputs, times, region, mask, n_loops=cfg.max_loops, need_hidden=True
        )
        ar = region == 0
        diff = ~ar
        expected = {
            "ar": torch.nn.functional.cross_entropy(logits[ar], targets[ar]),
            "diff": torch.nn.functional.cross_entropy(logits[diff], originals[diff]),
            "ver": torch.nn.functional.binary_cross_entropy_with_logits(
                verify[diff], (logits[diff].argmax(-1) == originals[diff]).float()
            ),
            "mtp": torch.nn.functional.cross_entropy(
                model.mtp_head(extras["hidden"][:, :-2][ar[:, :-2]]),
                originals[:, 2:][ar[:, :-2]],
            ),
        }
    for key, value in expected.items():
        torch.testing.assert_close(losses[key], value, atol=1e-6, rtol=1e-6)


def test_legacy_align_uses_the_detached_ar_distribution_as_teacher():
    """Pin the KL direction: KL(AR || diffusion), not its reverse."""
    torch.manual_seed(0)
    cfg = tiny_cfg(fast=False)
    model = MarianaLM(cfg).eval()
    _, batch, causal = make_batch(model, cfg)
    inputs, targets, originals, times, region, mask, flex = batch
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, cfg.max_loops,
    )
    zeros = torch.zeros_like(region)
    with torch.no_grad():
        logits_ar, _, _ = model(originals, zeros, zeros, causal)
        logits, _, _ = model(
            inputs, times, region, mask, n_loops=cfg.max_loops
        )
        ar = torch.log_softmax(logits_ar[:, :-1], dim=-1)
        diffusion = torch.log_softmax(logits[:, 1:], dim=-1)
        draft = region[:, 1:].float()
        n_draft = draft.sum()
        teacher_first = ((ar.exp() * (ar - diffusion)).sum(-1) * draft).sum() / n_draft
        diffusion_first = (
            (diffusion.exp() * (diffusion - ar)).sum(-1) * draft
        ).sum() / n_draft
    torch.testing.assert_close(
        losses["align"].detach(), teacher_first, atol=1e-6, rtol=1e-6
    )
    assert abs(float(diffusion_first - teacher_first)) > 1e-6


@pytest.mark.parametrize("fast", [True, False])
def test_narrow_batches_use_a_matching_causal_mask(fast):
    """corrupt_batch supports narrow smoke batches; legacy must too."""
    cfg = tiny_cfg(fast=fast)
    model = MarianaLM(cfg)
    width = 8  # shorter than cfg.ctx_len + 1
    x = torch.randint(0, 256, (2, width))
    inputs, targets, originals, times, region, mask, flex = corrupt_batch(x, cfg)
    assert inputs.shape == originals.shape == (2, width - 1)
    causal = make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0)
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, cfg.max_loops,
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_corrupt_batch_reports_the_real_minimum_row_width():
    cfg = tiny_cfg()
    with pytest.raises(ValueError, match=r"at least 3 bytes per row.*got 2 bytes"):
        corrupt_batch(torch.zeros(1, 2, dtype=torch.long), cfg)
    # BOS + one context byte + one target is the shortest usable row.
    inputs, targets, originals, times, region, mask, flex = corrupt_batch(
        torch.zeros(1, 3, dtype=torch.long), cfg
    )
    assert inputs.shape == originals.shape == (1, 2)
    assert (times >= 0).all() and (region >= 0).all() and (region <= 1).all()


def test_evaluate_builds_the_batch_on_the_model_device(monkeypatch):
    cfg = tiny_cfg()
    model = MarianaLM(cfg)
    seen = {}
    real = corrupt_batch

    def spy(x, cfg_, **kwargs):
        seen.update(kwargs)
        return real(x, cfg_, **kwargs)

    monkeypatch.setattr("mariana.train.corrupt_batch", spy)
    loader = [(torch.randint(0, 256, (2, cfg.ctx_len + 1)),)]
    result = evaluate(
        model, loader, torch.device("cpu"), cfg, Amp(torch.device("cpu")),
        make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0),
    )
    assert result and torch.isfinite(torch.tensor(result["total"]))
    assert seen.get("device") == torch.device("cpu")


def test_legacy_keeps_two_forward_passes():
    cfg = tiny_cfg(fast=False)
    model = CountingLM(cfg)
    _, batch, causal = make_batch(model, cfg)
    inputs, targets, originals, times, region, mask, flex = batch
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, cfg.max_loops,
    )
    assert model.forward_calls == 2
    assert torch.isfinite(losses["align"])


def test_legacy_ar_pass_uses_the_fused_causal_kernel(monkeypatch):
    """The clean AR pass must pass the flag, not a materialised (B,L,L) mask."""
    cfg = tiny_cfg(fast=False)
    model = MarianaLM(cfg)
    calls: list[tuple[tuple, dict]] = []
    original = MarianaLM.forward

    def spy(self, *args, **kwargs):
        calls.append((args, dict(kwargs)))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MarianaLM, "forward", spy)
    _, batch, causal = make_batch(model, cfg)
    inputs, targets, originals, times, region, mask, flex = batch
    hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, cfg.max_loops,
    )
    ar_args, ar_kwargs = calls[0]
    assert ar_kwargs.get("causal_attn") is True
    assert ar_args[3] is None, "the AR pass must not materialise a mask"
    assert "causal_attn" not in calls[1][1]


def test_auto_compile_covers_long_dense_and_latent_cuda_runs():
    cfg = Config()
    cuda = torch.device("cuda")
    assert auto_compile(cuda, cfg, AUTO_COMPILE_MIN_STEPS)
    assert not auto_compile(cuda, cfg, AUTO_COMPILE_MIN_STEPS - 1)
    assert not auto_compile(torch.device("cpu"), cfg, AUTO_COMPILE_MIN_STEPS * 10)
    # SAINT's static thought loop compiles profitably. MoE is excluded: the
    # grouped FFN graph break makes the net gain architecture-dependent.
    assert auto_compile(cuda, Config(use_latent=True), AUTO_COMPILE_MIN_STEPS)
    assert not auto_compile(
        cuda, Config(use_latent=True, use_moe=True), AUTO_COMPILE_MIN_STEPS
    )
    assert not auto_compile(cuda, Config(use_moe=True), AUTO_COMPILE_MIN_STEPS)


def test_compile_flag_is_a_tri_state_default():
    assert parse_args(["train"]).compile is None
    assert parse_args(["train", "--compile"]).compile is True
    assert parse_args(["train", "--no-compile"]).compile is False


def test_fast_prefix_ar_is_exact_clean_ar():
    cfg = tiny_cfg(fast=True)
    model = MarianaLM(cfg).eval()
    _, batch, causal = make_batch(model, cfg)
    inputs, _, originals, times, region, mask, _ = batch
    zeros = torch.zeros_like(region)
    with torch.no_grad():
        hybrid, _, _ = model(inputs, times, region, mask, n_loops=cfg.max_loops)
        clean, _, _ = model(originals, zeros, zeros, causal, n_loops=cfg.max_loops)
    prefix = region == 0
    torch.testing.assert_close(hybrid[prefix], clean[prefix], atol=1e-5, rtol=1e-5)


def test_fast_fully_clean_batch_has_zero_denoising_losses():
    cfg = tiny_cfg(fast=True)
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    originals = x[:, :-1]
    targets = x[:, 1:]
    times = torch.zeros_like(originals)
    region = torch.zeros_like(originals)
    mask = make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0)
    losses = hybrid_losses(
        model, originals, targets, originals, times, region, mask, None,
        cfg, mask, cfg.max_loops,
    )
    assert float(losses["diff"].detach()) == 0.0
    assert float(losses["ver"].detach()) == 0.0
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_vectorized_corruption_and_masks():
    cfg = tiny_cfg(fast=False)
    x = torch.randint(0, 256, (4, cfg.ctx_len + 1))
    before = x.clone()
    inputs, _, originals, times, region, masks, flex = corrupt_batch(x, cfg)
    assert torch.equal(x, before), "corruption must not mutate the dataset batch"
    assert flex is None
    assert inputs.shape == originals.shape == (4, cfg.ctx_len)
    assert (inputs[:, 0] == cfg.bos_token).all()
    assert (times[region == 0] == 0).all()
    assert (times[region == 1] > 0).all()
    for b in range(x.shape[0]):
        cutoff = int(region[b].argmax())
        expected = make_block_mask(cfg.ctx_len, cutoff, cfg.block_size)
        assert torch.equal(masks[b, 0], expected)
        # A single noise level is shared by each relative draft block.
        draft_times = times[b, cutoff:]
        for start in range(0, len(draft_times), cfg.block_size):
            block = draft_times[start : start + cfg.block_size]
            assert (block == block[0]).all()


def test_full_causal_annealing_masks_every_row_with_the_triangle():
    cfg = tiny_cfg(fast=False)
    x = torch.randint(0, 256, (3, cfg.ctx_len + 1))
    _, _, _, _, _, masks, _ = corrupt_batch(x, cfg, p_causal=1.0)
    expected = make_causal_mask(cfg.ctx_len)
    for b in range(x.shape[0]):
        assert torch.equal(masks[b, 0], expected)


def test_corrupt_batch_accepts_a_tensor_annealing_threshold():
    cfg = tiny_cfg(fast=True)
    x = torch.randint(0, 256, (3, cfg.ctx_len + 1))
    torch.manual_seed(7)
    scalar = corrupt_batch(x, cfg, p_causal=0.5)
    torch.manual_seed(7)
    tensor = corrupt_batch(x, cfg, p_causal=torch.tensor(0.5))
    for left, right in zip(scalar, tensor):
        if left is not None:
            assert torch.equal(left, right)


def test_compile_fast_objective_traces_and_runs_sprint_drv(monkeypatch):
    cfg = tiny_cfg(fast=True)
    model = MarianaLM(cfg)
    calls = []

    def fake_compile(fn, mode="default"):
        calls.append(mode)
        return fn

    monkeypatch.setattr("mariana.train.torch.compile", fake_compile)
    objective = compile_fast_objective(
        model, cfg, torch.device("cpu"), mode="max-autotune-no-cudagraphs"
    )
    assert objective is not None
    assert calls == ["max-autotune-no-cudagraphs"]
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    losses = objective(x, cfg.max_loops, torch.tensor(0.0))
    assert float(losses["align"].detach()) == 0.0
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert model.tok_emb.weight.grad is not None


def test_compile_fast_objective_declines_non_dense_fast_paths():
    for change in (
        {"fast_train": False},
        {"use_latent": True},
        {"use_moe": True},
        {"cf_loopt": True},
    ):
        cfg = tiny_cfg(fast=True)
        for name, value in change.items():
            setattr(cfg, name, value)
        assert compile_fast_objective(
            MarianaLM(cfg), cfg, torch.device("cpu")
        ) is None


def test_train_step_routes_sprint_drv_through_the_compiled_objective():
    cfg = tiny_cfg(fast=True)
    cfg.loop_dropout = False
    model = MarianaLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    calls = {}

    def objective(xb, n_loops, threshold):
        calls["shape"] = tuple(xb.shape)
        calls["n_loops"] = n_loops
        calls["threshold"] = float(threshold)
        loss = model.tok_emb(xb[:, :-1]).float().pow(2).mean()
        return {"total": loss, "ar": loss.detach(), "diff": loss.detach(),
                "align": loss.detach(), "ver": loss.detach()}

    with patch("mariana.train.corrupt_batch") as eager_corrupt:
        losses = train_step(
            model, x, torch.device("cpu"), cfg, Amp(torch.device("cpu")),
            None, False, torch.tensor(0.25), 1, False, optimizer, 0, 1,
            compiled_fast=objective,
        )
    eager_corrupt.assert_not_called()
    assert calls["shape"] == (2, cfg.ctx_len + 1)
    assert calls["n_loops"] == cfg.max_loops
    assert calls["threshold"] == 0.25
    assert torch.isfinite(losses["total"])


def test_moe_reference_path_matches_the_explicit_expert_loop():
    """The sorted reference dispatch must keep the per-expert math exact."""
    from mariana.model import SparseMoEFFN

    cfg = tiny_cfg()
    cfg.dim = 32
    cfg.mlp_mult = 2
    cfg.use_moe = True
    cfg.moe_experts = 3
    cfg.moe_topk = 2
    cfg.grouped_moe = False
    torch.manual_seed(0)
    moe = SparseMoEFFN(cfg)
    x = torch.randn(2, 5, cfg.dim)
    out, lb = moe(x)

    flat = x.reshape(-1, cfg.dim)
    probs = torch.softmax(moe.router(flat), dim=-1)
    weights, top = probs.topk(cfg.moe_topk, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-9)
    expected = torch.zeros_like(flat)
    for expert in range(cfg.moe_experts):
        rows, slot = (top == expert).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        xe = flat[rows]
        hidden = torch.nn.functional.silu(xe @ moe.gate[expert]) * (xe @ moe.up[expert])
        expected.index_add_(
            0, rows, (hidden @ moe.down[expert]) * weights[rows, slot].unsqueeze(-1)
        )
    torch.testing.assert_close(out.view(-1, cfg.dim), expected, atol=1e-5, rtol=1e-5)

    counts = torch.bincount(top.reshape(-1), minlength=cfg.moe_experts).float()
    fraction = counts / counts.sum().clamp_min(1.0)
    expected_lb = cfg.moe_experts * (fraction * probs.mean(0)).sum()
    torch.testing.assert_close(lb, expected_lb, atol=1e-6, rtol=1e-6)


def test_grouped_weight_grad_matches_the_expert_loop():
    """Balanced and collapsed routing must both produce exact weight grads."""
    from mariana.model import _grouped_weight_grad

    torch.manual_seed(0)
    experts, k, n = 4, 8, 6
    for counts in ([5, 5, 5, 5], [1, 0, 4, 3], [14, 2, 2, 2]):
        total = sum(counts)
        offsets = torch.tensor(counts, dtype=torch.int32).cumsum(0)
        x = torch.randn(total, k)
        grad = torch.randn(total, n)
        weight = torch.zeros(experts, k, n)
        actual = _grouped_weight_grad(x, grad, weight, offsets)
        expected = torch.zeros_like(weight)
        start = 0
        for expert, size in enumerate(counts):
            if size:
                expected[expert] = x[start : start + size].T @ grad[start : start + size]
            start += size
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_fast_cli_and_checkpoint_default():
    args = parse_args(["train", "--fast"])
    assert cfg_from_args(args).fast_train
    args = parse_args(["train", "--legacy"])
    assert not cfg_from_args(args).fast_train
    assert not Config.from_dict({}).fast_train


def test_quiet_attention_cli_and_config_round_trip():
    args = parse_args(["train", "--quiet-attention"])
    cfg = cfg_from_args(args)
    assert cfg.quiet_attention
    assert Config.from_dict(cfg.to_dict()).quiet_attention
    assert not cfg_from_args(parse_args(["train"])).quiet_attention
    assert not Config.from_dict({}).quiet_attention


@pytest.mark.parametrize("fast", [True, False])
def test_quiet_attention_trains_from_the_hybrid_mask(fast):
    """Both objectives must train QuietAttention through explicit masks."""
    cfg = tiny_cfg(fast=fast)
    cfg.quiet_attention = True
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    inputs, targets, originals, times, region, mask, flex = corrupt_batch(x, cfg)
    assert flex is None and mask is not None
    causal = make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0)
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, cfg.max_loops,
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA grouped-MM test")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_grouped_moe_matches_reference(dtype):
    from mariana.model import SparseMoEFFN

    cfg = tiny_cfg()
    cfg.dim = 64
    cfg.mlp_mult = 2
    cfg.use_moe = True
    cfg.moe_experts = 4
    cfg.moe_topk = 2
    cfg.grouped_moe = False
    reference = SparseMoEFFN(cfg).cuda()
    cfg.grouped_moe = True
    grouped = SparseMoEFFN(cfg).cuda()
    grouped.load_state_dict(reference.state_dict())
    x = torch.randn(4, 16, 64, device="cuda", requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=dtype):
        expected, expected_lb = reference(x)
        actual, actual_lb = grouped(y)
    expected.sum().backward()
    actual.sum().backward()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(actual_lb, expected_lb, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y.grad, x.grad, atol=2e-3, rtol=2e-3)
    for name, parameter in reference.named_parameters():
        actual_parameter = dict(grouped.named_parameters())[name]
        torch.testing.assert_close(
            actual_parameter.grad, parameter.grad, atol=2e-3, rtol=2e-3
        )

    optimizer = torch.optim.AdamW(grouped.parameters(), lr=1e-3)
    previous_version = grouped._gate_up_cache[0]
    optimizer.step()
    assert grouped._fused_gate_up() is not None
    assert grouped._gate_up_cache[0] != previous_version


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA grouped-MM test")
def test_grouped_moe_keeps_fp32_autocast_at_fp32_precision():
    """An fp32 autocast request must not silently select the fp16 kernel."""
    from mariana.model import SparseMoEFFN

    values = dict(
        dim=64, mlp_mult=2, use_moe=True, moe_experts=4, moe_topk=2,
        ctx_len=tiny_cfg().ctx_len, n_heads=4, n_pre=1, n_core=1, n_post=1,
        max_loops=2,
    )
    torch.manual_seed(0)
    reference = SparseMoEFFN(Config(grouped_moe=False, **values)).cuda()
    grouped = SparseMoEFFN(Config(grouped_moe=True, **values)).cuda()
    grouped.load_state_dict(reference.state_dict())
    x = torch.randn(4, 16, 64, device="cuda") * 8
    with torch.autocast("cuda", dtype=torch.float32):
        expected, expected_lb = reference(x)
        actual, actual_lb = grouped(x)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual_lb, expected_lb, atol=1e-6, rtol=1e-6)


def test_grouped_moe_cli_fallback():
    args = parse_args(["train", "--moe", "--no-grouped-moe"])
    assert not cfg_from_args(args).grouped_moe
    assert cfg_from_args(parse_args(["train", "--moe"])).grouped_moe


def test_grouped_moe_fused_cache_is_cleared_on_module_move():
    """The fused gate/up cache must not survive .to(device/dtype)."""
    from mariana.model import SparseMoEFFN

    cfg = tiny_cfg()
    cfg.dim = 64
    cfg.mlp_mult = 2
    cfg.use_moe = True
    cfg.moe_experts = 2
    cfg.moe_topk = 1
    cfg.grouped_moe = True
    module = SparseMoEFFN(cfg)
    assert module._fused_gate_up() is not None
    module.to(torch.float64)
    assert module._gate_up_cache is None


def test_small_corpus_validation_is_source_disjoint():
    train, val = build_dataset(bytes(range(100)), ctx=9)
    train_rows = {tuple(row.tolist()) for row in train}
    assert train.shape[0] > 0 and val.shape[0] > 0
    assert not any(tuple(row.tolist()) in train_rows for row in val)
    with pytest.raises(ValueError, match="disjoint train/validation split"):
        build_dataset(b"abc", ctx=9)


def test_oversized_batch_has_actionable_loader_error():
    with tempfile.TemporaryDirectory() as directory:
        corpus = os.path.join(directory, "corpus.txt")
        with open(corpus, "wb") as handle:
            handle.write(bytes(range(100)))
        args = parse_args([
            "train", "--data", corpus, "--checkpoint", os.path.join(directory, "model.pt"),
            "--ctx", "8", "--dim", "32", "--heads", "4", "--n-pre", "1",
            "--n-core", "1", "--n-post", "1", "--loops", "1",
            "--batch", "100000", "--steps", "1", "--no-gen", "--device", "cpu",
        ])
        with pytest.raises(ValueError, match="training loader is empty.*reduce --batch"):
            train_model(args, cfg_from_args(args), torch.device("cpu"))


def legacy_cfg() -> Config:
    return Config(
        ctx_len=32, dim=64, n_heads=4, n_pre=1, n_core=1, n_post=1,
        max_loops=2, block_size=16, mlp_mult=2,
    )


def test_corrupt_and_loss():
    cfg = legacy_cfg()
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (4, cfg.ctx_len + 1))
    inputs, targets, originals, times, region, attn_mask, flex_bm = corrupt_batch(x, cfg)
    assert inputs.shape == (4, cfg.ctx_len)
    assert (inputs[:, 0] == cfg.bos_token).all()
    assert (times[region == 0] == 0).all()
    causal = torch.tril(torch.ones(cfg.ctx_len, cfg.ctx_len)).bool().unsqueeze(0).unsqueeze(0)
    losses = hybrid_losses(model, inputs, targets, originals, times, region,
                           attn_mask, None, cfg, causal, cfg.max_loops)
    for k in ("ar", "diff", "align", "ver", "total"):
        assert k in losses and torch.isfinite(losses[k])
    losses["total"].backward()


def test_training_reduces_loss():
    cfg = legacy_cfg()
    model = MarianaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 256, (8, cfg.ctx_len + 1))
    causal = torch.tril(torch.ones(cfg.ctx_len, cfg.ctx_len)).bool().unsqueeze(0).unsqueeze(0)
    first = last = None
    for _ in range(8):
        inputs, targets, originals, times, region, attn_mask, _ = corrupt_batch(x, cfg)
        losses = hybrid_losses(model, inputs, targets, originals, times, region,
                               attn_mask, None, cfg, causal, cfg.max_loops)
        opt.zero_grad()
        losses["total"].backward()
        opt.step()
        first = first or float(losses["total"].detach())
        last = float(losses["total"].detach())
    assert last < first, f"loss did not decrease: {first} -> {last}"


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("ctx", [2, 3, 4])
def test_tiny_contexts_train_without_crashing(fast, ctx):
    cfg = Config(
        ctx_len=ctx, dim=32, n_heads=4, n_pre=1, n_core=1, n_post=1,
        max_loops=1, block_size=2, mlp_mult=2, fast_train=fast,
    )
    model = MarianaLM(cfg)
    x = torch.randint(0, 256, (2, ctx + 1))
    inputs, targets, originals, times, region, masks, flex = corrupt_batch(x, cfg)
    assert flex is None
    assert inputs.shape == originals.shape == (2, ctx)
    assert (inputs[:, 0] == cfg.bos_token).all()
    for row in range(2):
        cutoff = int(region[row].argmax())
        if region[row].any():
            expected = make_block_mask(ctx, cutoff, cfg.block_size)
            torch.testing.assert_close(masks[row, 0], expected)
    causal = make_causal_mask(ctx).unsqueeze(0).unsqueeze(0)
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, masks, flex,
        cfg, causal, cfg.max_loops,
    )
    for key in ("ar", "diff", "align", "ver", "total"):
        assert torch.isfinite(losses[key]), key


def test_flex_mask_receives_the_causal_annealing_rows():
    cfg = tiny_cfg(fast=False)
    captured = {}

    def fake_mask(cutoffs, ctx, block_size, device, causal_only=None):
        captured["causal_only"] = causal_only
        return "flex-mask"

    with patch("mariana.train.HAS_FLEX", True), patch(
        "mariana.train.build_flex_block_mask", fake_mask
    ):
        x = torch.randint(0, 256, (3, cfg.ctx_len + 1))
        batch = corrupt_batch(
            x, cfg, p_causal=1.0, use_flex=True, device=torch.device("cpu")
        )
    assert batch[5] is None and batch[6] == "flex-mask"
    assert captured["causal_only"].tolist() == [True, True, True]


def test_compiled_flex_requires_a_kernel_sized_head(monkeypatch):
    from mariana.train import _flex_available

    monkeypatch.setattr("mariana.train.HAS_FLEX", True)
    cfg = tiny_cfg()
    cuda = torch.device("cuda")
    cfg.dim, cfg.n_heads = 32, 4  # head size 8
    # The eager fallback materialises the score matrix and is much slower than
    # SDPA, so FlexAttention is only selected with torch.compile.
    assert not _flex_available(True, cfg, cuda, compiled=False)
    assert not _flex_available(True, cfg, cuda, compiled=True)
    cfg.dim = 64  # head size 16
    assert _flex_available(True, cfg, cuda, compiled=True)
    assert not _flex_available(True, cfg, cuda, compiled=False)
    assert not _flex_available(True, cfg, torch.device("cpu"), compiled=True)
    assert not _flex_available(False, cfg, cuda, compiled=True)


def test_a_failed_checkpoint_write_keeps_the_previous_file(tmp_path):
    cfg = tiny_cfg()
    model = MarianaLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    amp = Amp(torch.device("cpu"))
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, optimizer, cfg, 3, amp, False)
    assert torch.load(path, weights_only=False)["step"] == 3
    previous = path.read_bytes()

    def broken_save(state, target, *args, **kwargs):
        Path(target).write_bytes(b"partial checkpoint")
        raise RuntimeError("disk full")

    with patch("mariana.train.torch.save", side_effect=broken_save):
        with pytest.raises(RuntimeError, match="disk full"):
            save_checkpoint(path, model, optimizer, cfg, 4, amp, False)
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_resume_requires_an_existing_checkpoint(tmp_path):
    args = parse_args([
        "train", "--resume", "--checkpoint", str(tmp_path / "missing.pt"),
        "--ctx", "8", "--dim", "32", "--heads", "4", "--n-pre", "1",
        "--n-core", "1", "--n-post", "1", "--loops", "1", "--batch", "1",
        "--steps", "1", "--no-gen", "--device", "cpu",
    ])
    with pytest.raises(ValueError, match="--resume needs an existing checkpoint"):
        train_model(args, cfg_from_args(args), torch.device("cpu"))


def test_resume_rejects_an_ncm_checkpoint_early(tmp_path):
    checkpoint = tmp_path / "ncm.pt"
    torch.save({"stage": "generator", "step": 1, "model": {}, "cfg": {}}, checkpoint)
    args = parse_args([
        "train", "--resume", "--checkpoint", str(checkpoint),
        "--steps", "2", "--no-gen", "--device", "cpu",
    ])
    with pytest.raises(SystemExit, match="DRV-LM checkpoint"):
        cmd_train(args)


@pytest.mark.parametrize(
    ("dim", "heads", "message"),
    [(30, 4, "divisible by --heads"), (12, 4, "even head size")],
)
def test_invalid_geometry_is_rejected_before_training(dim, heads, message):
    args = parse_args([
        "train", "--ctx", "8", "--dim", str(dim), "--heads", str(heads),
        "--batch", "1", "--steps", "1", "--no-gen", "--device", "cpu",
    ])
    with pytest.raises(ValueError, match=message):
        train_model(args, cfg_from_args(args), torch.device("cpu"))


@pytest.mark.parametrize("flag", ["--n-pre", "--n-core", "--n-post"])
def test_negative_block_counts_are_rejected(flag):
    args = parse_args([
        "train", flag, "-1", "--steps", "1", "--no-gen", "--device", "cpu",
    ])
    with pytest.raises(ValueError, match="zero or greater"):
        train_model(args, cfg_from_args(args), torch.device("cpu"))


def test_negative_freeze_layers_are_rejected():
    args = parse_args([
        "train", "--freeze-layers", "-1", "--steps", "1", "--no-gen",
        "--device", "cpu",
    ])
    with pytest.raises(ValueError, match="zero or greater"):
        train_model(args, cfg_from_args(args), torch.device("cpu"))


def test_legacy_moe_load_balancing_covers_both_passes():
    cfg = tiny_cfg(fast=False)
    cfg.use_moe = True
    cfg.moe_experts = 2
    cfg.moe_topk = 1
    cfg.grouped_moe = False
    model = MarianaLM(cfg).eval()
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    inputs, targets, originals, times, region, mask, flex = corrupt_batch(x, cfg)
    causal = make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0)
    losses = hybrid_losses(
        model, inputs, targets, originals, times, region, mask, flex,
        cfg, causal, cfg.max_loops,
    )
    zeros = torch.zeros_like(region)
    with torch.no_grad():
        _, _, ar_extras = model(originals, zeros, zeros, causal)
        _, _, hybrid_extras = model(
            inputs, times, region, mask, n_loops=cfg.max_loops, block_mask=flex,
        )
    expected = (ar_extras["moe_lb"] + hybrid_extras["moe_lb"]) / 2
    torch.testing.assert_close(losses["moe_lb"].detach(), expected)
    assert torch.isfinite(losses["moe_lb_ar"])


def test_evaluate_restores_training_mode():
    cfg = tiny_cfg()
    model = MarianaLM(cfg)
    model.train()
    result = evaluate(
        model, [], torch.device("cpu"), cfg, Amp(torch.device("cpu")),
        make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0),
    )
    assert result == {} and model.training


def test_non_finite_gradients_skip_the_optimizer_step(monkeypatch, capsys):
    cfg = tiny_cfg()
    model = MarianaLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    steps = []
    original_step = optimizer.step

    def counted_step(*args, **kwargs):
        steps.append(1)
        return original_step(*args, **kwargs)

    monkeypatch.setattr(optimizer, "step", counted_step)
    monkeypatch.setattr(
        "mariana.train.torch.nn.utils.clip_grad_norm_",
        lambda *args, **kwargs: torch.tensor(float("inf")),
    )
    x = torch.randint(0, 256, (2, cfg.ctx_len + 1))
    causal = make_causal_mask(cfg.ctx_len).unsqueeze(0).unsqueeze(0)
    train_step(
        model, x, torch.device("cpu"), cfg, Amp(torch.device("cpu")), causal,
        False, 0.0, 1, True, optimizer, 0, 1,
    )
    assert steps == []
    assert "non-finite gradients" in capsys.readouterr().out
