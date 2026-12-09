# CF-LoopT: cross-frequency looping for a hybrid diffusion–autoregressive language model

**Whitepaper · Mariana v2.3.4 · 2026-12-08**

| | |
| --- | --- |
| Status | Implemented; no scale benchmark in this repository |
| Implementation | `mariana/cf_loopt.py`, `mariana/model.py`, `mariana/train.py`, `mariana/config.py` |
| Runbook | [cf-loopt.md](../cf-loopt.md) |
| Related | [Architecture spec](../../architecture.txt), [Sprint-DRV paper](sprint-drv.md), [SAINT paper](saint.md) |

## Abstract

A loop transformer runs a weight-shared block stack more than once before
producing an output. Mariana already uses this layout: a recurrent core is
shared across `max_loops` iterations, and loop dropout trains every depth as a
valid operating point. The baseline recurrence has four weaknesses. A shared
block cannot tell which iteration it is executing; repeated application drifts
away from the input; the recurrence has no multi-timescale memory; and only the
final loop is supervised.

**CF-LoopT** (Cross-Frequency Loop Transformer) addresses those weaknesses with
seven additives: a zero-initialised depth FiLM, a zero-initialised loop-index
embedding, gated re-injection of the token embedding, a fast working state
coupled to a slow depth-frequency state, a depth curriculum with a full-depth
floor, self-distilled any-depth supervision through the tied LM head, and an
auxiliary exit policy trained with an agreement BCE, a ponder-style
expected-depth cost, and a KL to a geometric halting prior. Every main-path
output starts at zero (zero parameters or a zero output gate), so enabling
CF-LoopT at step zero is numerically identical to the baseline recurrence; the
exit head is off the main path and only becomes an inference policy when
explicitly enabled. The technique is off by default; old checkpoints load with
`strict=True` and keep their exact parameter layout.

This paper describes the mechanism, its causality and cache argument, its
cost, and the evaluation protocol. It reports no capability or throughput
result: no completed study in this repository establishes that CF-LoopT
improves language modelling at scale.

## 1. Introduction

Looping is a way to buy depth without buying parameters. The same block stack
is applied repeatedly, so a model's computational depth at inference can differ
from its parameter count. Recent recurrent-depth work trains such a stack at
one or more loop counts and uses the extra iterations as latent computation
([Universal Transformers](https://arxiv.org/abs/1807.03819),
[Huginn](https://arxiv.org/abs/2502.05171)). Looped language models add
depth allocation to pretraining and use an entropy-regularised objective to
learn where to stop ([Ouro/LoopLM](https://arxiv.org/abs/2510.25741)).

Mariana's baseline implements the recurrence but not the surrounding training
machinery. The core blocks are shared, the loop count is sampled from
`1..max_loops`, and inference can stop when the hidden state converges. There is
no iteration signal inside the block, no input anchor, no state at more than one
timescale, and no objective at intermediate depths. The result is a recurrence
that is cheap but under-instrumented.

CF-LoopT is a training technique, not a new checkpoint format. It changes the
forward pass of the recurrent core and adds objectives; it does not add
transformer blocks, change attention, or alter the token vocabulary. When the
flag is off, the code path is the baseline path.

## 2. Baseline recurrence and its failure modes

Write the pre-core hidden state as `H_pre`. The baseline computes

$$
F_{k+1} = \operatorname{Core}(F_k), \qquad F_0 = H_{pre},
$$

for `k = 0 .. n_loops - 1`, then applies the post blocks. Four problems follow.

1. **Depth ambiguity.** Every iteration invokes the same function on a different
   input. The block has no parameter that says "first pass" or "third pass", so
   it cannot specialise its behaviour by depth.
2. **Drift.** Each pass is a residual update. Over several passes the state can
   move far from the representation the embedding produced. Re-injecting the
   input is a standard recurrent-depth remedy.
3. **No timescale separation.** A single state must simultaneously hold fast
   local corrections and a slow global summary. An exponential moving average
   over depth gives the slow summary its own path.
4. **Sparse supervision.** Only the final loop reaches the post blocks and the
   main LM loss. Earlier loops are trained only through their contribution to
   that final state, so they are not directly optimised as usable exits.

## 3. Mechanism

### 3.1 Depth conditioning, FiLM and input injection

For iteration `k`, let `(a_k, b_k)` be learned per-depth FiLM parameters, `e_k`
a learned loop embedding, and `g_k` a learned per-channel injection gate. With
base token embedding `E`:

$$
\hat F_k = (1 + a_k) \odot F_k + b_k + e_k + g_k \odot E.
$$

All four parameters are zero at initialisation. The first pass therefore starts
exactly where the baseline starts, and each subsequent pass can learn a
depth-specific affine modulation, a depth-specific offset, and an input anchor.
The FiLM path gives the shared block a multiplicative and additive handle on
the whole residual stream; the injection path is per channel, so a block can
re-inject only the channels it needs.

### 3.2 Cross-frequency fast/slow state

CF-LoopT keeps a slow state `S_k` alongside the fast working state `F_k`:

$$
C_k = \operatorname{Core}(\hat F_k),
$$

$$
F_{k+1} = C_k + \gamma \odot M\!\left(\left[\operatorname{RMS}(C_k);
\operatorname{RMS}(S_k)\right]\right),
$$

$$
S_{k+1} = S_k + \sigma(r_k) \odot \left(F_{k+1} - S_k\right),
$$

where `M` is a two-input linear mixer, `gamma` is a zero-initialised output
gate, and `r_k` is a learned per-loop, per-channel rate. The slow state is an
EMA over loop depth: early iterations move it quickly, later iterations can
learn to hold a stable anchor. The mixer is the only path from the slow state
back into the output, and its zero gate means the slow state cannot perturb the
baseline forward at step zero.

Both states are per token and per position. No pooling across the sequence is
used, so causality is unchanged and a KV-cached decode remains exact.

### 3.3 Depth curriculum

Training samples one depth `d` per micro-batch. When loop dropout is enabled,
the sampled ceiling ramps over training:

$$
\operatorname{ceil}_t = \max\left(1, \left\lceil K \left(0.5 + 0.5
\min\left(1, \frac{t}{T}\right)\right) \right\rceil\right),
$$

and the depth is uniform on `1..ceil_t`, except that a full-depth draw occurs
with probability `cf_full_depth_prob`. The floor matters: the final loop is the
only one that receives the post blocks and the main loss, so the maximum depth
must be exercised from the first step. The ramp reduces early activation memory
while the full-depth floor preserves the target operating point.

### 3.4 Any-depth supervision

For every intermediate loop `k = 1 .. d - 1`, the normalized fast state is
projected through the tied LM head:

$$
\hat y_k = \operatorname{LM}\!\left(\operatorname{RMSNorm}(F_k)\right).
$$

On the autoregressive positions, CF-LoopT adds a depth-weighted cross-entropy
and a predictive-entropy penalty:

$$
L_{depth} = \frac{\sum_{k=1}^{d-1} k \,
\operatorname{CE}(\hat y_k, y)}{\sum_{k=1}^{d-1} k},
$$

$$
L_{entropy} = \frac{1}{d-1} \sum_{k=1}^{d-1}
\operatorname{H}\!\left[\operatorname{softmax}(\hat y_k)\right].
$$

When the consistency weight is non-zero, each probe is also distilled toward
the stop-gradient final-output distribution:

$$
L_{consistency} = \frac{1}{d-1} \sum_{k=1}^{d-1}
\operatorname{KL}\!\left(
\operatorname{sg}\!\left[\log\operatorname{softmax}(y_{final})\right]
\,\|\,
\log\operatorname{softmax}(\hat y_k)
\right).
$$

The total objective is the existing Mariana loss plus
`w_cf_depth * L_depth + w_cf_entropy * L_entropy +
w_cf_consistency * L_consistency + w_cf_exit * L_exit +
w_cf_ponder * L_ponder + w_cf_prior * L_prior`. The deeper an intermediate
probe is, the
more its CE counts, because it is closer to the full-depth prediction.
Minimising probe entropy discourages an intermediate loop from remaining
deliberately flat, which is the property an early exit needs. The KL term gives
the probe a softer teacher than the hard target: it teaches the intermediate
state to reproduce the model's own final distribution, including its
uncertainty, rather than only the next-byte label. The entropy and consistency
terms are inspired by entropy-regularised depth allocation and early-exit
distillation in looped language models; this implementation is not the same
objective, and the default weights are deliberately small.

Both Sprint-DRV and the legacy objective take the probes from a sampled-depth
hybrid pass; because its clean prefix is exact causal AR, those prefix probes
are valid AR states. In Sprint-DRV the self-distillation teacher is that
sampled-depth final output. In the legacy objective it is the separate
full-depth AR pass. Only the legacy diffusion pass and the sampled-depth
probes use the reduced depth.

### 3.5 Learned exit policy and ponder cost

The supervision above makes intermediate states predictive, but it does not
say when to stop. CF-LoopT adds a small auxiliary head that reads the same
normalised fast state:

$$
q_k = \sigma\!\left(w^\top \operatorname{RMSNorm}(F_k) + b\right),
\qquad k = 1..d-1.
$$

With `z = argmax y_final` (stop-gradient) and `\hat z_k = argmax \hat y_k`, the
agreement target is `a_k = 1[\hat z_k = z]`, and the exit loss is the masked BCE
over AR positions and intermediate depths:

$$
L_{exit} = \frac{1}{(d-1)\,N} \sum_{k=1}^{d-1} \sum_{i \in AR}
\operatorname{BCE}\!\left(q_{k,i}, a_{k,i}\right).
$$

The head defines a survival distribution. The probability of reaching depth
`m` and then halting is `q_m \prod_{j=1}^{m-1}(1-q_j)`, with the final depth `d`
as the fallback, so the expected executed depth is

$$
\mathbb{E}[d] = \sum_{k=1}^{d-1} k\, q_k \prod_{j=1}^{k-1}(1-q_j) +
d \prod_{j=1}^{d-1}(1-q_j),
$$

and `L_ponder` is its mean over AR positions. `L_exit` calibrates the head
against observed agreement; `L_ponder` is the length cost that makes earlier
halting attractive. The two terms oppose each other when an early probe is
wrong, which is the intended trade-off. Defaults (`w_cf_exit = 0.1`,
`w_cf_ponder = 0.01`) keep the cost small relative to the main loss.

The expected depth controls only the mean. To calibrate the whole halting
distribution, CF-LoopT can also add a KL to a truncated geometric prior with
continuation rate `lambda`:

$$
\operatorname{prior}_k = (1-\lambda)\lambda^{k-1}\ \ (k < d), \qquad
\operatorname{prior}_d = \lambda^{d-1},
$$

$$
L_{prior} = \frac{1}{N} \sum_{i \in AR}
\operatorname{KL}\!\left(p_{model,i} \,\|\, \operatorname{prior}\right).
$$

At initialisation every `q_k` is `0.5`; with `lambda = 0.5` the model's halting
distribution is already the truncated geometric prior, so `L_prior` starts at
exactly zero and does not perturb the first steps. A policy that never halts
puts all mass at the final depth and pays `-\log(\lambda^{d-1})`. Larger
`lambda` values favour deeper halting. Defaults (`w_cf_prior = 0.01`,
`cf_prior_lambda = 0.5`) are deliberately small and depth-neutral at the start.

At inference, with threshold `tau` and no KV cache, the model stops after loop
`k < d-1` when the sequence-mean exit probability reaches `tau`; the post
blocks still run. `tau = 0` disables halting, training forwards ignore the
threshold, and any cached forward keeps the canonical depth. The head is trained
on the pre-post state while halting runs the post blocks, so the deployed rule
is an approximation that must be calibrated on validation. This is a
sequence-level policy, not a per-token adaptive-computation schedule.

## 4. Why the recurrence stays exact

- **Causality.** Depth embeddings, FiLM, injection gates, the mixer and the slow
  state are all per position. No path pools across `T`.
- **KV cache.** The cache stores one K/V pair per flattened layer and loop
  index. The loop index is deterministic, so a cached token sees the same
  conditioning as it would in a full forward. Fast/slow states are local to the
  current call and do not need to be cached across positions.
- **Exit policy.** The exit head is a readout on the normalised hidden state
  and never contributes to the returned logits. Halting only activates for an
  eval-mode, cache-free call with a non-zero threshold. A cached or exported
  decode therefore keeps the canonical depth and exact cache layout.
- **Initialisation.** `a_k`, `b_k`, `e_k`, `g_k`, `gamma` and the slow rates are
  zero or identity at step zero. A fresh CF-LoopT model and a baseline model
  with the same weights produce the same logits, up to floating-point addition
  of zero. The exit head has normal small weights but is off the main path.
- **Checkpoints.** `cfg.cf_loopt` defaults to `False`. Existing checkpoints do
  not contain CF parameters and load strictly into a baseline model. A
  CF-LoopT checkpoint stores its extra parameters in the same `.pt` file. A CF
  checkpoint saved before FiLM or the exit head existed is upgraded on resume:
  only those known additive keys may be missing, and they start at identity or
  fresh auxiliary initialisation.
- **Warm start.** `--init-from base.pt --cf-loopt` loads the base weights and
  leaves the new main-path parameters at zero, so the first forward is the base
  model. `--resume` requires the checkpoint that produced the model; adding CF
  parameters to a non-CF checkpoint is refused.
- **Loop count.** With CF enabled, `n_loops` must stay in `1..max_loops`,
  because the per-depth parameters are indexed by iteration. Changing
  `max_loops` on resume is refused for the same reason.

## 5. Implementation and cost

The technique lives in `mariana/cf_loopt.py`. `CrossFrequencyLoop.prepare`
runs before the shared core blocks and `CrossFrequencyLoop.couple` runs after
them. `MarianaLM.forward` interleaves those calls with the existing core loop,
optionally collects loop probes and exit logits, and implements the optional
cache-free halting rule. `train.py` samples the depth, adds the probe and exit
losses to both the Sprint-DRV and legacy objectives, and reports `cf_depth`,
`cf_entropy`, `cf_exit`, `cf_ponder` and `cf_prior` in the usual step log.

Parameter overhead is

$$
2D^2 + (5K + 2)D + 1
$$

for width `D` and maximum depth `K`: the mixer `2D^2`; loop embeddings,
injection gates, FiLM and slow rates `5KD`; the output gate and the exit-head
weight `2D`; and the exit bias `1`. There are no extra transformer blocks.
Runtime adds FiLM, the mixer and the exit-head readout once per loop; one
LM-head projection per intermediate loop when a probe weight is non-zero; and a
KL reduction when consistency is enabled. Probes are retained by autograd until
the loss is computed, so memory grows with
`(n_loops - 1) * batch * context * vocab`; the default depth of two adds one
probe. Halting skips core iterations at inference but still runs the post
blocks, so its speedup is bounded by the core share of the depth.

## 6. Evaluation protocol

The claim that CF-LoopT is a better loop transformer is an empirical question.
A useful comparison holds the corpus, tokenizer, parameter budget, seed and
optimizer schedule fixed and reports:

- validation AR and diffusion loss at equal optimizer steps, equal wall-clock
  time, and equal forward FLOPs;
- `cf_depth`, `cf_entropy`, `cf_consistency`, `cf_exit`, `cf_ponder` and
  `cf_prior` over training, to confirm the probes are learning and the exit
  policy is calibrating rather than collapsing;
- the learned halting distribution at several depths, to check that the prior
  and the agreement signal have not produced a degenerate all-first or
  all-final policy;
- a depth sweep at inference (`n_loops = 1..K`) with (a) canonical depth, (b)
  state-convergence halting and (c) learned exit thresholds, reporting loss,
  mean executed depth and bytes/s for each policy;
- speculative acceptance, because the AR and diffusion paths share the loop
  stack;
- ablations that zero the slow gate or FiLM, remove input injection, disable one
  of the probe objectives, disable the exit head, or replace curriculum sampling
  with uniform sampling.

No such scale study has been completed in this repository. Local smoke tests
verify shapes, gradients, zero-init equivalence, cache exactness and export
boundaries; they do not establish a quality improvement.

## 7. Limitations

- **Entropy weight.** Minimising probe entropy can over-sharpen intermediate
  predictions. The default `w_cf_entropy = 0.01` is small; raise it only with a
  validation sweep.
- **Self-distillation bias.** The consistency teacher is the model's own final
  output, so early probes can inherit its mistakes. Keep
  `w_cf_consistency` small, or disable it while the full-depth model is weak.
- **Exit calibration.** The exit head is trained on the pre-post probe state,
  but a deployed halt still runs the post blocks. The head's agreement estimate
  can therefore be pessimistic or optimistic. Calibrate the threshold on
  validation, and prefer a conservative threshold.
- **Sequence-level halting.** The policy uses the mean exit probability over the
  sequence; it does not choose a different depth per token, and cached decoding
  and exported runtimes always use the canonical depth.
- **Ponder and prior trade-off.** `w_cf_ponder` directly rewards shorter
  expected depth, and the geometric prior prefers a particular depth shape.
  With a large weight the model can halt before it is accurate. The defaults are
  deliberately small; sweep them against validation loss.
- **Memory.** Probe and exit logits are the main overhead. Disable
  `w_cf_depth`, `w_cf_entropy`, `w_cf_consistency`, `w_cf_exit` and
  `w_cf_ponder` to train the cross-frequency state without any probe projection.
- **Export.** GGUF and LLaMA-converted safetensors cannot represent the
  cross-frequency state and are refused with an actionable error. ONNX and raw
  safetensors keep the full model.
- **Depth changes.** The per-depth parameters are sized by `max_loops`.
  Resume with the checkpoint's depth; warm-start a new depth from a base
  checkpoint instead.
- **No capability claim.** A mechanism being implemented is not evidence that
  it reasons better, trains faster, or scales further.

## 8. References

- Dehghani et al., *Universal Transformers*, arXiv:1807.03819.
- Graves, A., *Adaptive Computation Time for Recurrent Neural Networks*,
  arXiv:1603.08983, 2016.
- Banino, A., Balaguer, J., Blundell, C., *PonderNet: Learning to Ponder*,
  arXiv:2107.05407, 2021.
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A
  Recurrent Depth Approach*, arXiv:2502.05171.
- Zhu et al., *Scaling Latent Reasoning via Looped Language Models*,
  arXiv:2510.25741.
- Mariana, *Sprint-DRV: single-pass training for a hybrid
  diffusion–autoregressive language model*, `docs/whitepapers/sprint-drv.md`.
- Mariana, *SAINT: structured, adaptive, hierarchical, reinforced thought*,
  `docs/whitepapers/saint.md`.
