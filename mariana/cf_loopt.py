"""CF-LoopT: cross-frequency loop transformer training.

The baseline DRV-LM already repeats a weight-shared core ``max_loops`` times,
which gives recurrent depth but no way for a block to know *which* iteration it
is running, no anchor against drift, and no supervision at intermediate depths.
CF-LoopT adds five pieces on top of that recurrence:

* **Depth conditioning** -- a zero-initialised loop embedding is added before
  each core pass, so shared blocks can specialise by iteration.
* **Input injection** -- the token embedding is re-injected through a
  zero-initialised per-loop gate before each pass (Universal Transformer /
  recurrent-depth practice). This keeps the working state anchored to the input
  instead of relying only on its own recurrence.
* **Cross-frequency state** -- each token carries a fast working state and a
  slow state that is an exponential moving average over loop depth. A gated
  mixer injects the slow state into the fast state, and a learned per-loop rate
  updates the slow state. Both paths are per-position, so the causal forward,
  lossless AR path and KV cache stay exact.
* **Curriculum depth sampling** -- shallow loops early, deeper loops as training
  progresses, with a full-depth floor so the maximum depth is always exercised.
* **Any-depth supervision** -- intermediate loop probes through the tied LM
  head provide a weighted cross-entropy, an entropy-regularised early-exit
  signal, and a self-distillation KL toward the stop-gradient final-output
  distribution. The KL teaches an intermediate state to reproduce the model's
  own final distribution, not only the hard next-byte target.

Every added path starts at zero (zero parameters or a zero output gate), so
enabling the technique at step zero is numerically identical to the baseline
recurrence. It is off by default, which keeps old checkpoints loadable with
``strict=True``.
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    """RMS-normalise without a learned scale (export-safe on old ONNX opsets)."""
    if torch.onnx.is_in_onnx_export():
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return F.rms_norm(x, (x.shape[-1],), None, 1e-6)


class CrossFrequencyLoop(nn.Module):
    """Depth conditioning, input injection and fast/slow loop coupling.

    ``prepare`` runs before the shared core blocks of one iteration;
    ``couple`` runs after them. The initial slow state is the pre-core hidden
    state, which makes the first update a bounded correction rather than a
    second, independent representation.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.max_loops < 1:
            raise ValueError("CF-LoopT needs max_loops >= 1")
        self.max_loops = int(cfg.max_loops)
        # Bare parameters (not Embedding modules) stay out of the generic
        # model initialiser and keep their exact zero initialisation.
        self.loop_embed = nn.Parameter(torch.zeros(self.max_loops, cfg.dim))
        self.inject = nn.Parameter(torch.zeros(self.max_loops, cfg.dim))
        # Depth-conditioned FiLM: zero scale/shift means an exact identity at
        # initialisation while still giving every iteration an expressive
        # per-depth modulation of the working state.
        self.film = nn.Parameter(torch.zeros(self.max_loops, 2 * cfg.dim))
        self.gate = nn.Parameter(torch.zeros(cfg.dim))
        self.rate_logits = nn.Parameter(torch.zeros(self.max_loops, cfg.dim))
        self.mix = nn.Linear(2 * cfg.dim, cfg.dim, bias=False)
        nn.init.normal_(self.mix.weight, std=0.02)
        # Auxiliary exit policy. It is not on the main forward path, so a random
        # initial head cannot change the baseline output; training calibrates it.
        self.exit_head = nn.Linear(cfg.dim, 1)
        nn.init.normal_(self.exit_head.weight, std=0.02)
        nn.init.zeros_(self.exit_head.bias)

    def prepare(self, fast: torch.Tensor, base: torch.Tensor, loop_index: int):
        """Condition one core pass on its depth and re-inject the input."""
        if not 0 <= loop_index < self.max_loops:
            raise IndexError(
                f"loop index {loop_index} is outside 0..{self.max_loops - 1}; "
                "raise cfg.max_loops to run more iterations"
            )
        scale, shift = self.film[loop_index].chunk(2)
        fast = torch.addcmul(shift, fast, 1.0 + scale)
        return (
            fast
            + self.loop_embed[loop_index]
            + self.inject[loop_index] * base
        )

    def couple(self, fast: torch.Tensor, slow: torch.Tensor, loop_index: int):
        """Mix the slow anchor into the fast state, then advance the anchor."""
        delta = self.mix(torch.cat((_rms_norm(fast), _rms_norm(slow)), dim=-1))
        fast = fast + self.gate * delta
        rate = torch.sigmoid(self.rate_logits[loop_index])
        slow = slow + rate * (fast - slow)
        return fast, slow


def sample_loop_count(cfg: Config, step: int | None = None,
                      total_steps: int | None = None, rng=None) -> int:
    """Sample one training depth for CF-LoopT.

    ``loop_dropout=False`` always uses the full depth. Otherwise the sampled
    ceiling ramps from roughly half depth to ``max_loops`` over training, and
    ``cf_full_depth_prob`` keeps the maximum depth in the mix from the first
    step. The full-depth floor matters because the final loop is the only one
    that reaches the post blocks and the main LM loss.
    """
    source = random if rng is None else rng
    max_loops = max(1, int(cfg.max_loops))
    if max_loops == 1:
        return 1
    if not cfg.loop_dropout:
        return max_loops
    ceiling = max_loops
    if cfg.cf_loop_curriculum and step is not None and total_steps:
        progress = min(1.0, max(0.0, float(step) / float(max(total_steps, 1))))
        ceiling = max(1, math.ceil(max_loops * (0.5 + 0.5 * progress)))
    if source.random() < float(cfg.cf_full_depth_prob):
        return max_loops
    return source.randint(1, ceiling)


def cf_loop_losses(loop_logits, targets: torch.Tensor,
                   ar_mask: torch.Tensor, final_logits=None,
                   exit_logits=None,
                   prior_lambda: float = 0.5) -> dict[str, torch.Tensor]:
    """Weighted any-depth CE, entropy, self-distillation, and exit losses.

    ``loop_logits`` holds one ``(B, T, vocab)`` probe per intermediate loop.
    Deeper probes receive a larger CE weight because they are closer to the
    full-depth prediction. Entropy is minimised so an intermediate loop becomes
    a usable early exit instead of staying deliberately flat. When
    ``final_logits`` is supplied, each probe is also pulled toward the
    stop-gradient final-output distribution with a KL term; this gives the probe
    a softer teacher than the hard target alone.

    ``exit_logits`` holds one ``(B, T)`` halting logit per intermediate loop.
    Each is trained to predict whether that probe already agrees with the final
    argmax; ``cf_ponder`` is the resulting expected loop depth. This is the
    training signal for cache-free adaptive halting. ``cf_prior`` is the KL
    between the per-position halting distribution and a truncated geometric
    prior with continuation rate ``prior_lambda``; it calibrates the whole
    depth distribution instead of only its mean.
    """
    if not 0.0 < prior_lambda < 1.0:
        raise ValueError(
            "prior_lambda must be between 0 and 1 (exclusive); "
            f"got {prior_lambda}"
        )
    probes = tuple(loop_logits)
    if not probes:
        return {}
    if targets.ndim != 2 or ar_mask.shape != targets.shape:
        raise ValueError(
            "loop supervision expects 2-D targets and a matching AR mask; "
            f"got targets {tuple(targets.shape)} and mask {tuple(ar_mask.shape)}"
        )
    vocab = probes[0].shape[-1] if probes[0].ndim == 3 else None
    if vocab is None:
        raise ValueError(
            "loop probe logits must be (batch, time, vocab); "
            f"probe 1 has shape {tuple(probes[0].shape)}"
        )
    exit_probes = tuple(exit_logits) if exit_logits is not None else ()
    if exit_probes:
        if final_logits is None:
            raise ValueError(
                "exit supervision needs final_logits to define the agreement target"
            )
        if len(exit_probes) != len(probes):
            raise ValueError(
                "exit logits and loop probes must cover the same intermediate "
                f"depths; got {len(exit_probes)} and {len(probes)}"
            )
    if final_logits is not None:
        if final_logits.ndim != 3 or final_logits.shape[:2] != targets.shape:
            raise ValueError(
                "final logits must be (batch, time, vocab) matching the AR "
                f"targets; got {tuple(final_logits.shape)} and "
                f"{tuple(targets.shape)}"
            )
        if final_logits.shape[-1] != vocab:
            raise ValueError(
                "final logits and loop probes must share one vocabulary size; "
                f"got {final_logits.shape[-1]} and {vocab}"
            )
    flat_targets = targets.reshape(-1)
    flat_mask = ar_mask.reshape(-1).bool()
    n_ar = flat_mask.sum().clamp_min(1)
    teacher = (
        F.log_softmax(final_logits.reshape(-1, final_logits.shape[-1]).float(), dim=-1)
        .detach()
        if final_logits is not None else None
    )
    final_argmax = (
        final_logits.detach().argmax(-1).reshape(-1)
        if final_logits is not None else None
    )

    depth_terms: list[tuple[int, torch.Tensor]] = []
    entropy_terms: list[torch.Tensor] = []
    consistency_terms: list[torch.Tensor] = []
    exit_terms: list[torch.Tensor] = []
    for depth, logits in enumerate(probes, start=1):
        if logits.ndim != 3:
            raise ValueError(
                "loop probe logits must be (batch, time, vocab); "
                f"probe {depth} has shape {tuple(logits.shape)}"
            )
        if logits.shape[:2] != targets.shape:
            raise ValueError(
                "loop probe shape does not match the AR targets: "
                f"probe {tuple(logits.shape)}, targets {tuple(targets.shape)}"
            )
        if logits.shape[-1] != vocab:
            raise ValueError(
                f"loop probe {depth} vocabulary does not match probe 1: "
                f"{logits.shape[-1]} vs {vocab}"
            )
        flat = logits.reshape(-1, logits.shape[-1])
        ce = F.cross_entropy(flat, flat_targets, reduction="none")
        depth_terms.append((depth, (ce * flat_mask).sum() / n_ar))
        logp = F.log_softmax(flat.float(), dim=-1)
        entropy = -(logp.exp() * logp).sum(-1)
        entropy_terms.append((entropy * flat_mask).sum() / n_ar)
        if teacher is not None:
            kl = F.kl_div(logp, teacher, log_target=True, reduction="none").sum(-1)
            consistency_terms.append((kl.clamp_min(0.0) * flat_mask).sum() / n_ar)
        if exit_probes:
            exit = exit_probes[depth - 1].float()
            if exit.ndim != 2 or exit.shape != targets.shape:
                raise ValueError(
                    "exit logits must be (batch, time) matching the AR targets; "
                    f"probe {depth} has shape {tuple(exit.shape)}"
                )
            agree = (logits.argmax(-1).reshape(-1) == final_argmax).float()
            bce = F.binary_cross_entropy_with_logits(
                exit.reshape(-1), agree, reduction="none"
            )
            exit_terms.append((bce * flat_mask).sum() / n_ar)

    weight_total = sum(depth for depth, _ in depth_terms)
    weighted = sum(depth * term for depth, term in depth_terms)
    result = {
        "cf_depth": weighted / weight_total,
        "cf_entropy": sum(entropy_terms) / len(entropy_terms),
    }
    if consistency_terms:
        result["cf_consistency"] = sum(consistency_terms) / len(consistency_terms)
    if exit_terms:
        result["cf_exit"] = sum(exit_terms) / len(exit_terms)
        survival = torch.ones_like(exit_probes[0], dtype=torch.float32)
        expected = torch.zeros_like(exit_probes[0], dtype=torch.float32)
        prior_kl = torch.zeros_like(exit_probes[0], dtype=torch.float32)
        log_lambda = math.log(prior_lambda)
        log_one_minus = math.log1p(-prior_lambda)
        for depth, exit in enumerate(exit_probes, start=1):
            halt = torch.sigmoid(exit.float())
            halt_prob = halt * survival
            expected = expected + depth * halt_prob
            prior_log = log_one_minus + (depth - 1) * log_lambda
            prior_kl = prior_kl + halt_prob * (
                halt_prob.clamp_min(1e-8).log() - prior_log
            )
            survival = survival * (1.0 - halt)
        final_depth = len(probes) + 1
        expected = expected + final_depth * survival
        prior_kl = prior_kl + survival * (
            survival.clamp_min(1e-8).log() - (final_depth - 1) * log_lambda
        )
        result["cf_ponder"] = (expected.reshape(-1) * flat_mask).sum() / n_ar
        result["cf_prior"] = (
            prior_kl.clamp_min(0.0).reshape(-1) * flat_mask
        ).sum() / n_ar
    return result


def cf_parameter_count(cfg: Config) -> int:
    """Extra parameters added by CF-LoopT for sizing estimates."""
    if not cfg.cf_loopt:
        return 0
    dim, loops = cfg.dim, cfg.max_loops
    # mixer, loop embedding/injection/FiLM, output gate, slow rates, exit head
    return 2 * dim * dim + (5 * loops + 2) * dim + 1
