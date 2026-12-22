# Mariana-NCM

> **Whitepaper:** [NCM](whitepapers/ncm.md) covers the tokenizer and generator
> design, objectives, inference controls, and evaluation protocol in full. This
> page is the practical runbook.

Mariana's `--ncm` mode is a byte-level implementation of **Next-Concept Modeling** (NCM),
with additional training and inference mechanisms aimed at the failure modes of
the original design. It is separate from Mariana's DRV-LM checkpoints and export
path.

References: [paper](https://arxiv.org/abs/2610.14162),
[reference implementation](https://github.com/HazyResearch/ncm), and
[project blog](https://hazyresearch.stanford.edu/blog/2026-10-12-ncm).

## Model

Stage 1 is a multiscale residual VQ autoencoder. For target bytes `x`, its encoder
produces `z`. Level `k` downsamples the remaining residual to `l_k` positions,
assigns each position to that level's nearest codebook entry, and upsamples the
correction. Cumulative reconstructions are therefore coarse to fine:

```
z_hat(k) = z_hat(k-1) + Upsample_k(codebook_k(r_k))
r_k = argmin distance(Downsample_k(z - z_hat(k-1)), codebook_k)
```

The default 128-byte ladder is `(1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)`,
matching the reference TinyStories/LM1B hierarchy. The 512-byte recipe uses 14
gradual levels instead of the former five-level `1,32,128,256,512` ladder.
Changing the ladder requires retraining both stages because the tokenizer is frozen.
Stage 2 predicts every level from the previous cumulative reconstruction. A training
forward contains every level with block-diagonal target attention: positions in a
level attend to each other and the prompt, but not to other target levels. Thus
all positions in a level are predicted in parallel, and sampling needs one
generator evaluation per level rather than one per byte.

Prompt bytes use prefix-LM attention. Prompt positions attend to other valid
prompt positions, never to targets. Target positions attend to the prompt and
their own level. RoPE positions restart at zero for each target level.

The stage-2 loss follows equation 10 of the NCM paper. If `L_k` is the mean
cross-entropy at level `k`, its weight is
`l_k^(1-alpha) / sum_j(l_j^(1-alpha))`. Thus `alpha=0` weights every code
position equally and `alpha=1` weights every level equally.

## Improvements over the basic recipe

- **Per-example nested dropout:** each tokenizer batch mixes different hierarchy
  cutoffs across rows, with separate full and truncated reconstruction losses.
  Full and truncated latents share one batched decoder call; disabling nested
  dropout removes the duplicate decoder call entirely.
- **All-prefix VQ supervision:** new tokenizers average commitment and quantization
  error over every cumulative reconstruction, matching the reference objective
  instead of supervising only one random prefix and the final result. Older
  checkpoints retain their original selected/full-prefix VQ objective on resume.
- **Fast, self-maintaining quantization:** the first batch seeds each codebook
  with its own residual vectors instead of random normal entries, and dead-code
  recovery scales its threshold by the level's expected code occupancy. On a
  6.4 MB code corpus this lifted tokenizer codebook usage from 5.3% to 51.6% at
  step 100 (reconstruction accuracy 95.1% to 99.8%) and kept EMA updates from
  optimizer gradients. Expired codes are still reassigned to high-error
  residual vectors.
- **Learned local resampling:** zero-initialized convolutional refinements start
  from area/linear interpolation. Straight-through gradients are limited to
  level-0 downsampling, as in the reference; applying them at higher residual
  levels is unstable. Upsampling refinements train at every level.
- **Codebook-consistent generator heads:** new tokenizers default to the reference
  implementation's normalized negative squared Euclidean distance, matching the
  quantizer's nearest-neighbor rule. A learned inverse temperature and per-code
  bias remain trainable. Frozen normalization statistics are cached and refreshed
  after checkpoint loads. Generators inherit tokenizer compatibility settings, so
  format-1 tokenizers use legacy cosine heads; existing generators retain their
  trained head type on resume. New generators also use depth-scaled residual
  projection initialization for stable deep-stack training.
- **Model-error training:** in addition to level-dependent random corruption,
  self-conditioned passes feed back the generator's own clean-prefix predictions
  while keeping clean target codes. A small consistency loss limits distribution
  drift. New runs default to corruption `0.7` and self-conditioning `0.5`
  (the reference recipe uses `0.5` and `0.25`): this raises free-running bytes
  at a small teacher-forced cost, which is the trade-off that matters for
  generation.
- **Error-aware decoding:** `--robust-recon` (new-run default `0.5`) decodes a
  latent rebuilt from randomly corrupted codes and trains the decoder and
  upsampling refiners on it. This matches the latent distribution the frozen
  decoder sees when the generator runs on its own coarse predictions, and it
  improved both `free_bytes` and teacher-forced accuracy in the matched runs
  below. Set `--robust-recon 0` to reproduce the reference stage-1 objective;
  old checkpoints resume with `0` automatically.
- **Prefix-robust training (opt-in):** `--prefix-noise` and `--prefix-dropout`
  perturb the cumulative prefix latent so the generator sees prefixes closer to
  its own free-running errors. `--byte-weight` and `--free-byte-weight` add a
  frozen-decoder byte-reconstruction auxiliary on teacher-forced or free-running
  codes. The measured effects are mixed across ladders, so all four default to
  off; see the few-run section below.
- **Reconstruction-error refiner:** a bidirectional byte refiner is trained on
  actual autoencoder mistakes plus random masking. Evaluation is deterministic;
  random repair masks are training-only. At inference it only rewrites
  low-confidence byte positions and accepts refinements that do not reduce
  confidence.
- **Prompt KV reuse:** prompt keys/values are computed once and shared by all
  levels. Cached and uncached greedy decoding are tested for exact agreement.
  Metrics count this prompt-prefill call separately from per-level calls.
- **Adaptive computation:** an optional decoder-confidence threshold can stop at
  a partial hierarchy. The minimum useful prefix is enforced, and batched runs
  use the least-confident row so one easy candidate cannot truncate harder rows.
  Extra decoder evaluations are reported separately from generator evaluations.
- **Guidance and consensus:** classifier-free guidance is available after prompt
  dropout training. Guidance ramps from zero at the coarsest level to the requested
  scale at the finest level, matching the reference; `--constant-guidance` retains
  the old fixed-scale behavior. Multiple candidates can be generated as a batch
  and selected by byte-agreement minimum Bayes risk (MBR).
- **Full-corpus target coverage:** generator windows advance by `ctx_len`, so their
  non-overlapping targets cover the corpus instead of skipping every prompt region.
  Stage 1 trains on full `ctx_len` rows rather than discarding prompt bytes. Both
  stages use identical source cutoffs, including small-corpus boundary cases, so
  stage-1 training cannot leak into stage-2 validation.
- **Higher-throughput training:** frozen upsampling is grouped across levels,
  code losses and corruption are vectorized, full prompt batches share broadcast
  attention masks, and code-only encoding avoids unused reconstruction metrics.
  The block-diagonal hierarchy attention runs the prompt and each active level
  as independent SDPA segments instead of one dense quadratic mask, and splits
  Q/K/V with `torch.split` so backward concatenates segment gradients once
  rather than zero-filling the full sequence per slice. RoPE tables are computed
  once per forward and shared by every block; training paths avoid host
  synchronizations (a Python update counter and scatter-add histograms replace
  CUDA `bincount`/buffer reads, padding hints are derived on the CPU batch, and
  truncated rows use one index list instead of repeated boolean-index
  `nonzero`), nested reconstruction reuses one full cross-entropy pass, robust
  corruption is vectorized across levels, final-latent reconstruction skips the
  prefix stack and cumsum, grouped refiner weights are cached while the frozen
  tokenizer is unchanged, and RMSNorm reuses its autocast weight cast under
  no-grad. Blocks use the shared fused SwiGLU kernel when it is available.
  Optional `torch.compile` fuses the remaining generator forward/backward path;
  `--flex` additionally skips cross-level attention blocks with dynamic padding
  handled exactly by a score modifier. On the reference RTX 4060 laptop with
  torch 2.15, CUDA bf16 AMP, batch 32 and the default 128-byte ladder (two
  alternating rounds), tokenizer step time measured 50.8–53.7→36.6–46.1 ms,
  generator step time 207.3–224.2→179.9–189.8 ms at the default self-condition
  0.5 / prompt-dropout 0.1 (165.8–181.9→139.0–148.2 ms with self-conditioning
  off), and cached greedy generation 62.2–66.6→58.8–59.9 ms. `--flex` remains
  opt-in; benchmark it on your build before keeping it on a long run.
- **Sampled level training:** levels are independent under the block-diagonal
  hierarchy mask, so `--sample-levels N` packs N uniformly sampled levels into
  one forward pass and skips the rest. The loss rescales the sampled terms by
  `K/N`, making it an unbiased estimate of the full level objective; evaluation
  and `FREE` still use every level. This is the largest throughput knob (see the
  measured table below); it needs `--byte-weight 0 --free-byte-weight 0` because
  both byte auxiliaries reconstruct the full hierarchy.
- **Reusable frozen codes:** `--cache-codes` stores stage-1 codes in compact CPU
  tensors for repeated-epoch generator training. Cache construction is isolated
  from the training RNG, and cached/uncached updates are regression-tested.
- **Selective regularization:** AdamW decay applies to matrix/tensor weights, not
  norms, biases, or scalar temperatures. Older one-group optimizer checkpoints
  resume with their moments mapped by parameter identity into the new
  decay/no-decay groups, not by position in the reordered group.
- **Operational safety:** device-independent AMP, gradient accumulation, atomic
  checkpoints, resume support, and no tokenizer or transformer dependency beyond
  PyTorch. `--flex` requires CUDA or XPU because FlexAttention has no backward
  kernel on CPU/MPS. `--resume` fails with an actionable message when the
  checkpoint it would continue is missing, has the wrong stage, or does not
  match the current architecture; `--steps` must exceed the saved step. Unscaled
  nonfinite gradients abort before they can corrupt weights; fp16 GradScaler
  retains its normal overflow-skip behavior. Checkpoints record LR-cycle
  boundaries so completed and partially completed runs resume correctly. An
  output name that would overwrite the base generator's companion tokenizer is
  rejected rather than backing it up and replacing it with a generator.

These are implemented design improvements, not a claim of a measured quality or
speed advantage on a particular dataset. That requires matched training and
wall-clock benchmarks. In particular, the two-step smoke run used in development
is a correctness check, not a language-quality result.

## Train

Activate the repository environment first. The examples use CPU for portability;
omit `--device cpu` to select CUDA/XPU/MPS automatically.

### One-command training

`train --ncm` runs both stages. `--ncm-tokenizer-steps` controls the tokenizer
and `--steps` controls the generator; `--no-gen` skips the final demo:

```bash
python mariana.py train --ncm \
  --ncm-tokenizer-steps 10000 --steps 20000 --batch 32 --grad-accum 2 \
  --ctx 128 --dim 256 --heads 8 --ncm-prefix 64 \
  --ncm-levels 1,8,16,24,32,40,52,64,76,92,108,128 \
  --ncm-tokenizer trained-model/mariana-ncm-tokenizer.pt \
  --checkpoint trained-model/mariana-ncm.pt --no-gen
```

With no `--data`, the command uses Mariana's small built-in demo corpus; pass
`--data path/to/corpus.txt` for real training. Generator checkpoints include a
frozen copy of the tokenizer, so generation needs only `--checkpoint`.

For long generator runs, `--compile` can remove Python/kernel overhead; its first
steps include a one-time compilation cost, so benchmark it on the exact build.
`--flex` exploits the block-sparse hierarchy mask but requires an attention head
dimension of at least 16; unsupported sizes fail before training with an
actionable error. FlexAttention is opt-in, and on the reference RTX 4060 / torch
2.15 it measured slower than the dense SDPA mask (with or without `--compile`);
`--sample-levels` is the reliable speed path on that setup.
Advanced `ncm` commands also offer `--cache-codes` for repeated-epoch generator
training; the integrated
`train --ncm` spelling is `--ncm-cache-codes`. This avoids repeatedly encoding the
same frozen targets. The cache uses 16-bit codes for codebooks up to 32,768 entries
and 32-bit codes above that. It is most useful when its startup and CPU-memory
costs amortize over several epochs; single-epoch runs normally leave it disabled.
Both options work with resume and do not change the checkpoint format.

Mariana Studio exposes the same controls under **Advanced settings** when NCM is
selected. Smart options recommend compile and FlexAttention on compatible CUDA
systems, while tokenizer-only modes suppress generator-only flags. The model
gateway and OpenAI-compatible API accept the NCM inference options (guidance
scheduling, top-k, early exit, byte refinement, and MBR candidates); ordinary
DRV generation is unaffected.

### Few-run training

When the budget is a few hundred generator steps, two settings matter more than
the rest.

The generator learning-rate default is `1e-3`. On a 7.6 MB English sample with
the paper ladder, 800 steps at `1e-3` reached teacher code accuracy 0.312 versus
0.229 at `3e-4`, with the same seed, batch and step count. Warmup and cosine
decay otherwise behave as before.

The ladder is a quality/speed trade-off. The paper ladder spends one of its
twelve evaluations on a single global code. That code has high entropy on
varied text, and when it is wrong every finer level is conditioned on a
different residual. A shorter ladder removes both the unpredictable global code
and several error-compounding steps. With the same tokenizer budget, generator
steps and batch, the measured free-running byte accuracy was:

| Ladder | Levels | Free bytes | Notes |
| --- | --- | --- | --- |
| `1,8,...,128` | 12 | 0.080 | paper ladder; one global code |
| `32,48,64,80,96,112,128` | 7 | 0.123 | fewer steps of compounding |
| `64,96,128` | 3 | 0.150 | best in this sweep |
| `96,128` | 2 | 0.098 | |
| `128` | 1 | 0.071 | no coarse draft; hardest per-level task |

`free_bytes` is the fraction of generated bytes that match the tokenizer's
decode of the true codes. It is a short-run diagnostic, not a language-quality
score. The tokenizer reconstructed at least 99.98% of the same validation
window, so the gap is generator drift, not the reconstruction ceiling.

When the budget is wall-clock rather than steps, train a uniformly sampled
subset of levels per micro-batch. The level chunks never attend to each
other, so the sampled subset is packed into one exact forward pass, and the
`K/N` reweighted loss is unbiased for the full objective:

```bash
python mariana.py ncm generator --device cuda \
  --tokenizer trained-model/mariana-ncm-tokenizer.pt \
  --checkpoint trained-model/mariana-ncm-fast.pt \
  --steps 20000 --batch 32 --sample-levels 4 --cache-codes
```

On the reference RTX 4060 laptop, torch 2.15, batch 32, 12-level ladder, the
measured generator step time was 178 ms with all levels, 73 ms with 6 levels
(2.4x), and 55 ms with 4 levels (3.2x); those timings used self-condition
`0.25`, and the current `0.5` default adds a teacher pass on half the steps.
The sampled loss is noisier: keep the
batch at 32 or raise `--grad-accum`, and read `VAL`/`FREE` (which still use
every level) rather than a single step's loss. `--ncm-sample-levels` is the
integrated `train --ncm` spelling. Byte auxiliaries need every level and are
rejected with sampling.

### Measured short-run recipe

The defaults for new runs are corruption `0.7`, self-conditioning `0.5` and
`--robust-recon 0.5`. On a 6.4 MB held-out code corpus (300 tokenizer steps,
300 generator steps, batch 32, seed 42) the measured 3-level (`64,96,128`)
results were:

| Profile | `free_bytes` | Teacher accuracy | 300 generator steps |
| --- | --- | --- | --- |
| reference defaults (`0.5`, `0.25`, robust 0) | 0.109 | 0.357 | 23.1 s |
| corruption 0.7 + self-condition 0.5 | 0.151 | 0.271 | 29.7 s |
| + sample-init codebooks and robust decoding | **0.165** | **0.400** | 30.5 s |
| best profile with `--sample-levels 2` | 0.166 | 0.332 | **23.3 s** |

The same corruption/self-conditioning change on the 12-level paper ladder moved
`free_bytes` from 0.091 to 0.119 at the same 300-step budget. These are
short-run diagnostics on one corpus, not a claim about long-training quality;
report `VAL`, `FREE`, wall-clock and the exact corpus with any comparison.

For a few-run experiment use the 3- or 7-level ladder:

```bash
python mariana.py ncm train --device cuda --ctx 128 --prefix 64 \
  --levels 64,96,128 --tokenizer-steps 600 --steps 800 --batch 32 \
  --generator-lr 1e-3 --sample-levels 2 --no-gen \
  --tokenizer trained-model/ncm-few-tokenizer.pt \
  --checkpoint trained-model/ncm-few-generator.pt
```

`FREE` reports free-running code accuracy overall and by level, plus
`free_bytes`; watch the gap between `VAL` and `FREE`. Optional stabilizers:

- `--prefix-noise 0.5` adds Gaussian noise to the cumulative prefix latent
  during training. On the paper ladder it raised free code accuracy from 0.0053
  to 0.0071 at 800 steps, while teacher accuracy fell from 0.312 to 0.292.
- `--prefix-dropout` zeroes the prefix latent per row. `1.0` removes the
  hierarchy signal and is a diagnostic, not a recommended setting.
- `--byte-weight` and `--free-byte-weight` add a frozen-decoder
  byte-reconstruction loss on teacher-forced or free-running codes. They change
  the code/byte trade-off and were mixed across ladders; both are off by
  default.

One seed and one corpus cannot establish state-of-the-art quality. The measured
result is that short runs are limited by free-running drift: the teacher-forced
code objective asks for the true code even when the prefix is wrong, and the
frozen residual hierarchy cannot always correct that error. Report `FREE`,
`free_bytes`, NFE and wall-clock together; a low teacher-forced loss alone is
not evidence of usable generation.

### Tiny correctness run

The advanced `ncm train` form exposes every architecture option while retaining
the same two-stage behavior:

```bash
python mariana.py ncm train \
  --device cpu --tokenizer-steps 20 --steps 20 --batch 4 \
  --ctx 32 --prefix 16 --levels 2,4,8,16,32 \
  --latent-dim 32 --dim 64 --heads 4 --codebook-size 64 \
  --encoder-layers 1 --decoder-layers 1 --refiner-layers 1 \
  --generator-layers 1 --eval-every 20 --no-gen \
  --tokenizer trained-model/ncm-tiny-tokenizer.pt \
  --checkpoint trained-model/ncm-tiny-generator.pt

python mariana.py ncm gen \
  --device cpu --checkpoint trained-model/ncm-tiny-generator.pt \
  --prompt "KING: " --gen-len 32 --show-levels
```

Use `python mariana.py ncm tokenizer` or `python mariana.py ncm generator` to
run only one stage. `tokenize` remains an alias for `tokenizer`.

Resume with the same integrated command and a new total generator step count:

```bash
python mariana.py train --ncm --resume --steps 30000 \
  --checkpoint trained-model/mariana-ncm.pt \
  --ncm-tokenizer trained-model/mariana-ncm-tokenizer.pt \
  --data path/to/corpus.txt --no-gen
```

This resumes the generator when its checkpoint exists, or the tokenizer when only
that stage exists. Checkpoint architecture and objective settings take precedence
on integrated resume; passing `--dim`, `--heads`, `--generator-layers`, or
`--dropout` with `--resume` is rejected before loading, and saved prefix-noise,
prefix-dropout, byte-weight, and free-byte-weight values are kept instead of
being replaced by parser defaults. Use the standalone `ncm generator --resume`
command when you deliberately want to override those objective settings. The
requested total step count must exceed the saved step. Resuming a format-1
generator applies the corrected objective, resets its optimizer, and restarts
warmup/cosine scheduling over the additional steps without replacing its trained
heads. It writes format-2 checkpoints; format-1 inference remains backward-compatible.
Current checkpoints also record the active LR-cycle start and total steps. Extending
a completed cycle starts a fresh warmup/cosine cycle over only the additional steps;
resuming an unfinished cycle preserves its origin instead of introducing an LR jump.

## Generate and inspect

```bash
# Standard NCM: one parallel code prediction per level.
python mariana.py ncm gen --prompt "KING: " --gen-len 128 --temperature 0.8

# Greedy cached baseline and a visible coarse-to-fine trajectory.
python mariana.py ncm gen --prompt "KING: " --temperature 0 --show-levels

# Optional adaptive/refined/guided inference.
python mariana.py ncm gen --early-exit 0.995 --refine-steps 2 --guidance 0.5

# Eight candidates, selected by average agreement with the other candidates.
python mariana.py ncm gen --candidates 8 --temperature 1.0 --gen-len 128

# Isolate the autoencoder's reconstruction ceiling before training a generator.
python mariana.py ncm reconstruct \
  --checkpoint trained-model/mariana-ncm-tokenizer.pt \
  --text "A reconstruction example." --show-levels
```

`--gen-len` is capped by the checkpoint's fixed `ctx_len`; this version does not
claim variable-length or multi-window autoregressive decoding. `--no-cache` is a
correctness/benchmarking option, not the recommended default.

## Metrics and evaluation

Tokenizer logs include reconstruction loss/accuracy, VQ loss, refiner loss,
batch codebook utilization, and normalized codebook perplexity. Generator logs
include clean-code cross-entropy by level, code accuracy, self-conditioning
frequency, and consistency loss. Each generator evaluation also prints `FREE`:
greedy free-running code accuracy overall and per level, plus `free_bytes`, the
fraction of bytes that match the tokenizer's decode of the true codes. A large
gap between `VAL` and `FREE` exposes error accumulation that teacher-forced loss
hides; `free_bytes` is the end-to-end short-run diagnostic.
New runs default to conditioning corruption `0.7` and self-conditioning `0.5`;
the reference's selected TinyStories recipe uses `0.5` and `0.25`. The higher
values trade teacher-forced loss for free-running bytes, which is the metric
that matters at generation time; pass `--corruption 0.5 --self-condition 0.25`
to reproduce the reference recipe. `--self-condition 0` disables the additional
model-error pass. The tokenizer's `robust` metric is the decoder loss on
corrupted-code latents (`--robust-recon`, default `0.5`). Consistency KL is
averaged per code position before applying its weight. Check the printed epoch
estimate as well:
runs covering only a few hundredths of an epoch are correctness checks, not
language-quality training.

A useful evaluation must report separately:

1. Full-hierarchy and per-level tokenizer reconstruction accuracy.
2. Codebook utilization/perplexity and dead-code recovery over training.
3. Teacher-forced and self-conditioned code loss by level.
4. Generated-text quality and diversity against a matched AR/diffusion baseline.
5. Wall-clock time and memory, not just NFE. Include candidate multiplicity,
   guidance, early-exit decoder calls, and refiner calls in the inference budget.
6. Cached versus uncached outputs and timing. Do not compare a cached NCM number
   with an uncached baseline.

The fixed byte hierarchy also has a hard information ceiling: generated text
cannot be expected to exceed the frozen tokenizer's reconstruction fidelity.
Measure that ceiling first. Larger codebooks, a finer final ladder, or a stronger
refiner may be needed for exact formats such as code or Sudoku.

## Files

```
mariana/cli.py              train/gen --ncm flags and advanced ncm subcommand
mariana/ncm/config.py       serializable architecture and training configuration
mariana/ncm/layers.py       RoPE transformer blocks, sampling, MBR
mariana/ncm/quantizer.py    multiscale residual VQ, EMA, dead-code recovery
mariana/ncm/tokenizer.py    autoencoder and confidence-guided byte refiner
mariana/ncm/generator.py    parallel level prediction and cached generation
mariana/ncm/train.py        two-stage data/training/checkpoint loops
mariana/ncm/cli.py          tokenizer/generator/gen/reconstruct commands
tests/test_ncm.py          tiny CPU correctness tests
```
