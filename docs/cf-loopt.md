# CF-LoopT runbook

> **Whitepaper:** [CF-LoopT](whitepapers/cf-loopt.md) covers the mechanism,
> the causality/cache argument, the cost model and the evaluation protocol.
> This page is the practical runbook.

CF-LoopT adds a cross-frequency fast/slow loop state, depth-conditioned FiLM
and input injection, curriculum depth sampling, any-depth supervision, and a
prior-regularised learned exit policy with an optional cache-free halting rule
to the existing recurrent core. It is a training technique, not a new
checkpoint format, and it is **off by default**.

## Quick start

```bash
python -m mariana train --fast --cf-loopt \
  --data trained-model/teacher-corpus.txt \
  --checkpoint trained-model/mariana-cf-loopt.pt \
  --batch 16 --ctx 256 --steps 5000 --eval-every 250 \
  --no-gen --device cuda
```

`--legacy` works with the same flag; it takes the probes from the sampled-depth
hybrid pass and uses its full-depth AR pass as the self-distillation teacher.
The default probe weights are `--w-cf-depth 0.2`,
`--w-cf-entropy 0.01`, `--w-cf-consistency 0.05`, `--w-cf-exit 0.1`,
`--w-cf-ponder 0.01`, `--w-cf-prior 0.01`, and `--cf-prior-lambda 0.5`.

Watch `cf_depth`, `cf_entropy`, `cf_consistency`, `cf_exit`, `cf_ponder`, and
`cf_prior` in the step log. Both Sprint-DRV and legacy take probes from the
sampled-depth hybrid pass, so they appear only on steps where the sampled depth
is greater than one. A falling `cf_depth` with a non-collapsing `cf_entropy` is
the expected signal; if `cf_entropy` collapses toward zero, reduce
`--w-cf-entropy`. `cf_exit` is the auxiliary agreement BCE: it should fall as
intermediate probes begin to match the model's final prediction. `cf_ponder` is
the expected number of core loops under the learned exit policy; a falling
value means the policy is learning to halt earlier, which is useful only if
validation loss does not rise. `cf_prior` is the KL to a truncated geometric
halting prior; it is zero when the policy matches the prior and grows when the
policy drifts toward never halting or always halting at the first loop. Tune
`--w-cf-ponder` and `--w-cf-prior` against validation, not against these
metrics alone.

## Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--cf-loopt` | off | Enable the cross-frequency loop state and any-depth supervision. |
| `--w-cf-depth` | `0.2` | Weight of the depth-weighted cross-entropy on intermediate probes. |
| `--w-cf-entropy` | `0.01` | Weight of the predictive-entropy penalty on intermediate probes. |
| `--w-cf-consistency` | `0.05` | Weight of the KL self-distillation from each intermediate probe to the stop-gradient final-output distribution. |
| `--w-cf-exit` | `0.1` | Weight of the auxiliary exit-policy BCE. It trains the head to predict whether a probe already agrees with the final-output argmax. |
| `--w-cf-ponder` | `0.01` | Weight of the expected-depth (ponder) cost. Small positive values calibrate earlier exits; keep it small and validate accuracy. |
| `--w-cf-prior` | `0.01` | Weight of the KL between the halting distribution and a truncated geometric prior. This calibrates the shape of the depth distribution, not only its mean. |
| `--cf-prior-lambda` | `0.5` | Continuation rate of the geometric prior. At `0.5`, the initial all-`0.5` exit policy matches the prior exactly, so the term starts at zero; values closer to `1` favour deeper halting. |
| `--cf-halt-threshold` | `0` | Mean exit probability that triggers cache-free inference halting. `0` disables halting; it is stored in the checkpoint config. |
| `--no-cf-curriculum` | off | Disable the depth ramp; the full-depth floor still applies. |
| `--cf-full-depth-prob` | `0.25` | Probability of drawing `max_loops` on a loop-dropout step. |

`--loops` still sets `max_loops`. The full-depth floor keeps the maximum depth
in the mix from the first step; the curriculum reduces the shallow ceiling
early in training. Any depth of 1 or more is valid: depths 2..N train the
intermediate probes and exit policy, while depth 1 has no intermediate probes,
so those losses are inactive. Studio's Train view defaults to 3 recurrent loops,
and Smart Options preserves an explicitly requested depth.

## Warm start from a base checkpoint

Every CF-LoopT main-path output is zero-initialised, so the first forward after
enabling it is the base model. The auxiliary exit head is freshly initialised
but is not on the main forward path, so it cannot change those logits. Use
`--init-from` (not `--resume`):

```bash
python -m mariana train --fast --cf-loopt \
  --init-from trained-model/mariana-base.pt \
  --checkpoint trained-model/mariana-cf-loopt.pt \
  --data trained-model/teacher-corpus.txt \
  --steps 3000 --no-gen --device cuda
```

`--init-from` resets the optimizer and step counter. `--resume` refuses to add
CF parameters to a checkpoint trained without them because resuming must use
the exact model layout that produced the checkpoint. A CF checkpoint saved
before depth FiLM or the exit head existed is upgraded on resume: the missing
parameters are loaded as identity FiLM and a fresh auxiliary exit head, with a
note printed. All other missing or unexpected parameters remain an error.

## Changing depth

The loop embeddings, FiLM parameters, injection gates and slow rates are sized
by `max_loops`. A CF-LoopT checkpoint therefore cannot be resumed with a
different `--loops`. Warm-start a new depth from a non-CF base checkpoint
instead:

```bash
python -m mariana train --fast --cf-loopt --loops 4 \
  --init-from trained-model/mariana-base.pt \
  --checkpoint trained-model/mariana-cf-loopt-4.pt ...
```

## Adaptive halting (cache-free evaluation)

The exit head is exposed as an optional, eval-only halting rule:

```python
with torch.no_grad():
    logits, _, extras = model(
        tokens, times, region, mask, exit_threshold=cfg.cf_halt_threshold,
    )
```

After each intermediate loop the model computes the mean exit probability over
the sequence and stops when it reaches `exit_threshold`. The post blocks still
run, so the returned logits are a valid early-exit output. The rule is
deliberately conservative:

- It is **eval-only**. Training forwards ignore the threshold, so a random or
  uncalibrated head cannot alter optimisation.
- It is **cache-free**. A KV cache must contain one entry per canonical loop,
  so cached decoding and all generation paths keep the full depth. Do not pass
  a cache together with a non-zero threshold; the model ignores it.
- It is **sequence-level**. The head predicts per-position agreement, and the
  rule uses the mean probability. A token-wise depth schedule would need a
  masked, per-position cache and is not implemented.
- It is **approximate**. The head is trained on the pre-post probe state while
  halting still runs the post blocks. Calibrate the threshold on validation
  loss and `cf_ponder`; a high threshold is safer than an aggressive one.

The head trains whenever `--w-cf-exit` or `--w-cf-ponder` is non-zero,
independently of the threshold, so a checkpoint can be trained first and
calibrated afterwards. `--cf-halt-threshold` records the value in the
checkpoint config, but ordinary `generate`, `chat`, Studio and exported runtimes
always use the canonical depth. The flag is for cache-free batch scoring and for
experiments that call the model directly.

## Export

GGUF and LLaMA-converted safetensors cannot represent the cross-frequency state;
the converter refuses them with an actionable error. Use ONNX for a graph that
contains the full CF forward, or raw safetensors for the unmodified weights:

```bash
python -m mariana export --format onnx --checkpoint trained-model/mariana-cf-loopt.pt
python -m mariana export --format safetensors --raw \
  --checkpoint trained-model/mariana-cf-loopt.pt
```

A sparse-MoE + CF-LoopT checkpoint uses the same ONNX and raw-safetensors paths;
GGUF and LLaMA-format safetensors remain unavailable. Studio Deploy offers ONNX
and Safetensors for that combination and passes `--raw` automatically.

In Studio's Deploy workspace, a CF checkpoint lists ONNX and
Safetensors (raw) only; GGUF and All are rejected before a job starts.

The ordinary GGUF path still works for a checkpoint trained without
`--cf-loopt`.

## Ablations

Useful controls for a local study:

- **Slow state off:** set `cfg.cf_loopt.gate` to zero after loading (or train
  with the mixer gate frozen) and compare at the same step count.
- **No depth FiLM:** zero `cfg.cf_loopt.film` after loading; the forward returns
  to the pre-FiLM recurrence.
- **No input injection:** zero the `inject` parameter.
- **No any-depth supervision:** run with `--w-cf-depth 0 --w-cf-entropy 0
  --w-cf-consistency 0`; the cross-frequency state and curriculum still train.
- **No self-distillation:** keep the CE probe loss with `--w-cf-consistency 0`
  and compare early-loop CE and entropy.
- **No exit policy:** run with `--w-cf-exit 0 --w-cf-ponder 0 --w-cf-prior 0`;
  the exit head is not trained and no halting experiment is meaningful.
- **No halting prior:** keep the exit BCE and set `--w-cf-prior 0`; compare the
  learned depth distribution and validation loss with and without the prior.
- **Prior rate sweep:** compare `--cf-prior-lambda 0.25`, `0.5` and `0.9` at a
  fixed exit weight; report mean executed depth and validation loss.
- **Halting sweep:** after training, evaluate cache-free forwards with
  `exit_threshold` in `0.5, 0.75, 0.9, 0.95` and report validation loss against
  mean executed depth. Compare with state-convergence halting at the same loss.
- **Uniform depth:** add `--no-cf-curriculum` and compare the depth sweep.
- **Depth sweep:** evaluate a trained checkpoint at its stored depth. To
  compare loop counts, warm-start a new CF run from a non-CF base checkpoint
  with another `--loops`; a CF checkpoint cannot be resumed or warm-started
  with a different depth.

## Tests

```bash
python -m pytest tests/test_cf_loopt.py -q
python -m pytest tests/test_model.py tests/test_train.py tests/test_export.py -q
```

The tests cover zero-init baseline equivalence, cached-decode exactness,
gradients through the probes and exit head, sampling behavior, exit/ponder/prior
math and validation, cache-free halting, checkpoint upgrade, CLI wiring and the
export boundary.

## Limitations

- The probe and exit losses add one LM-head projection and one small linear
  projection per intermediate loop and retain those logits for backward.
  Reduce `max_loops` or disable the probe weights if memory is tight.
- The probes and the exit head read the pre-post-block fast state. A deployed
  halt still runs the post blocks, so the head's agreement estimate can be
  pessimistic or optimistic; calibrate the threshold on validation.
- Halting is sequence-level and cache-free. Cached generation and exported
  runtimes always use the canonical depth.
- Entropy regularisation can over-sharpen early predictions, and a strong
  ponder or prior weight can buy depth reduction with accuracy. The geometric
  prior is a preference over depths, not a correctness guarantee. Tune all three
  on validation, not on training loss alone.
- Self-distillation inherits the final model's mistakes. Keep the consistency
  weight small, or disable it when the full-depth model is still weak.
- No scale benchmark in this repository establishes a quality gain. See the
  whitepaper's evaluation protocol before claiming one.
