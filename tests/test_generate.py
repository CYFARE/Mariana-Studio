"""Generation: Draft-Refine-Verify and the autoregressive baseline."""

from __future__ import annotations

import pytest
import torch

from mariana.config import Config
from mariana.generate import (
    _accept_draft_block,
    ar_generate,
    draft_refine_verify,
)
from mariana.model import MarianaLM


def tiny_cfg() -> Config:
    return Config(
        ctx_len=32, dim=64, n_heads=4, n_pre=1, n_core=1, n_post=1,
        max_loops=2, block_size=16, mlp_mult=2,
    )


def test_generation_runs():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    out, acc, tps, _ = draft_refine_verify(
        model, b"HELLO: ", max_new_tokens=16, n_steps=2,
        device=torch.device("cpu"), cfg=cfg,
    )
    assert len(out) > 0
    out_ar, _, _ = ar_generate(model, b"HELLO: ", max_new_tokens=8,
                               device=torch.device("cpu"), cfg=cfg)
    assert len(out_ar) > 0


def test_generation_runs_with_quiet_attention():
    """Cached AR decode and draft verification must both handle the sink."""
    cfg = tiny_cfg()
    cfg.quiet_attention = True
    model = MarianaLM(cfg).eval()
    out, _, _, _ = draft_refine_verify(
        model, b"HELLO: ", max_new_tokens=8, n_steps=1,
        device=torch.device("cpu"), cfg=cfg,
    )
    assert isinstance(out, bytes) and out
    out_ar, _, _ = ar_generate(
        model, b"HELLO: ", max_new_tokens=4,
        device=torch.device("cpu"), cfg=cfg,
    )
    assert isinstance(out_ar, bytes) and out_ar


def test_generation_accepts_the_default_string_device():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    out, _, _, _ = draft_refine_verify(
        model, b"HELLO: ", max_new_tokens=2, draft_len=2, n_steps=1,
        temperature=0.0, cfg=cfg,
    )
    assert isinstance(out, bytes) and out
    out_ar, _, _ = ar_generate(
        model, b"HELLO: ", max_new_tokens=2, temperature=0.0, cfg=cfg,
    )
    assert isinstance(out_ar, bytes) and out_ar


def test_zero_refinement_steps_are_rejected():
    cfg = tiny_cfg()
    model = MarianaLM(cfg).eval()
    with pytest.raises(ValueError, match="n_steps must be at least 1"):
        draft_refine_verify(
            model, b"HELLO: ", max_new_tokens=2, draft_len=2, n_steps=0,
            temperature=0.0, cfg=cfg,
        )


def test_speculative_acceptance_accepts_a_matching_distribution():
    """When p == q the rejection sampler must accept every draft token."""
    distribution = torch.tensor([0.5, 0.5, 0.0, 0.0])
    logits = torch.log(distribution).view(1, 1, -1)
    tokens = torch.tensor([0, 1, 0])
    probs = distribution.expand(3, -1).clone()
    commit, accepted, rejected = _accept_draft_block(
        logits.expand(1, 3, -1), tokens, probs, 1.0, [2, 3]
    )
    assert commit == [0, 1, 0]
    assert accepted == 3
    assert rejected is False


def test_speculative_acceptance_resamples_an_impossible_token():
    """A draft token with zero target mass is rejected and resampled from p."""
    target = torch.tensor([0.0, 0.0, 1.0, 0.0])
    draft = torch.tensor([1.0, 0.0, 0.0, 0.0])
    logits = torch.log(target).view(1, 1, -1)
    commit, accepted, rejected = _accept_draft_block(
        logits, torch.tensor([0]), draft.view(1, -1), 1.0, [1, 3]
    )
    assert rejected is True and accepted == 0
    assert commit == [2]


def test_speculative_acceptance_stops_at_the_first_rejection():
    """Only the prefix before the first rejection may commit."""
    p = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    tokens = torch.tensor([0, 1, 2])
    logits = torch.log(p).view(1, 1, -1).expand(1, 3, -1)
    probs = torch.stack([
        p, p, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ])
    commit, accepted, rejected = _accept_draft_block(
        logits, tokens, probs, 1.0, [4, 5]
    )
    assert rejected is True
    assert accepted == 2
    assert commit == [0, 1, 1]


def test_speculative_acceptance_rejects_banned_tokens():
    p = torch.tensor([0.7, 0.3, 0.0, 0.0])
    logits = torch.log(p).view(1, 1, -1)
    probs = torch.tensor([[0.7, 0.3, 0.0, 0.0]])
    commit, accepted, rejected = _accept_draft_block(
        logits, torch.tensor([0]), probs, 1.0, [0, 3]
    )
    assert rejected is True and accepted == 0
    assert commit == [1]
