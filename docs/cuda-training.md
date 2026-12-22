# CUDA training: what runs on the GPU and how to verify it

Mariana's DRV-LM trainer is CUDA-first: `--device auto` selects CUDA before
XPU, MPS or CPU, mixed precision picks bf16 on Ampere-and-newer GPUs, and the
dense training step keeps its hot path on the device. This page records the
December 2026 CUDA audit, the settings that are enabled automatically, and how
to reproduce the measurements.

The Sprint-DRV objective itself is described in
[fast-training.md](fast-training.md) and the
[Sprint-DRV whitepaper](whitepapers/sprint-drv.md). This page is about the
systems layer: which kernels run where, when compilation is worth it, and which
CUDA features are deliberately not used.

## What is GPU-accelerated

| Stage | CUDA implementation |
| --- | --- |
| Corpus chunks | `uint8` rows, pinned batches, non-blocking host-to-device copy. Batch corruption and every attention mask are built with tensor ops on the training device. |
| Conditioning | The time MLP runs over the `n_time_buckets` table and each block projects that small table once per forward, then embeds it by `times`. Token-sized `dim -> 6*dim` adaLN GEMMs (and their backward) become a tiny GEMM plus lookup; bucket 0 stays the exact zero identity. |
| Matmuls | bf16 autocast (fp16 with `GradScaler` only when bf16 is unavailable), TF32 for the remaining fp32 work. |
| Norm / activations | Native fused `F.rms_norm`; `addcmul` for adaLN modulation and residual gating. The SwiGLU product uses a fused Triton kernel on CUDA tiles above 32k elements (one pass instead of silu + multiply, and one backward pass for both input gradients); smaller tiles and every non-CUDA path use the in-place eager form. |
| RoPE | Cosine/sine tables computed once per forward and shared by Q, K and every block. The rotation uses a fused Triton kernel on CUDA (at least 4k elements) and a complex64 multiply on CPU fp32; both replace four strided elementwise passes with one. |
| Attention | Clean causal passes pass `causal_attn=True`, so SDPA can launch the fused FlashAttention kernel with `is_causal=True` and no `(B,1,L,L)` mask. The hybrid AR/diffusion pass uses the equivalent memory-efficient SDPA mask. QuietAttention models materialise the causal mask instead (see below) and keep the same fused SDPA backends. |
| Decoding | The clean AR path (`zero_conditioning`) skips the relative time/region embeddings and the per-block adaLN projection, whose output is exactly zero. Callers that never read the verifier head pass `need_verify=False`. Speculative acceptance is vectorised over the whole draft block, and draft refinement uses an on-device mask instead of a per-token Python list. |
| Losses | Fixed-shape cross-entropies and masked reductions; detached metrics accumulate on device and synchronise once per logging interval. |
| Optimiser | Fused AdamW on CUDA, `set_to_none=True` gradient reset, one non-finite-gradient read per optimiser step. |
| MoE | Optional grouped CUDA AMP GEMMs with fused gate/up projections; reference kernels on CPU/fp32. `torch.compile` graph-breaks the grouped FFN so its custom autograd stays eager while the rest of the model compiles. |
| Compilation | `torch.compile` on CUDA for long dense runs (see below). Dense Sprint-DRV compiles corruption, mask construction, forward and losses as one graph; latent/SAINT, MoE, CF-LoopT and Flex compile the model. |

`--flex` is available, but FlexAttention is only selected together with
`torch.compile`. Without compilation PyTorch uses an unfused reference
implementation that materialises the score matrix; in this audit it was more
than five times slower than SDPA, so the trainer now declines the request and
prints the reason.

## Defaults and flags

| Situation | Behaviour |
| --- | --- |
| `python mariana.py train --device cuda` | CUDA selected; bf16 autocast; TF32/high fp32 policy; fused SDPA backends enabled; fused AdamW. |
| Dense or latent/SAINT CUDA run of 1000+ optimiser steps | `torch.compile` is enabled automatically. `--compile` forces it, `--no-compile` forces eager. Dense Sprint-DRV compiles the whole objective (corruption, masks, forward, losses) with the annealing threshold passed as a device scalar so the graph's guards stay stable; latent/SAINT compiles the model. |
| Sparse-MoE run (with or without SAINT) | Auto-compilation is off. Explicit `--compile` graph-breaks the grouped FFN, and the net gain is architecture-dependent: faster on a separate shallow 3-block profile (140.2 vs 156.4 ms/step) but slower on the default deep MoE+SAINT profile (292.2 vs 273.3 ms/step). |
| Short CUDA run (< 1000 steps) | Eager by default; compilation startup is not amortised. |
| `--flex` | Requires `--compile` and a head size of at least 16; otherwise SDPA masks are used with an explanatory message. |
| Studio Train view | The UI `compile` toggle is authoritative: the backend passes `--compile` or `--no-compile` explicitly. Smart Options recommends compilation for CUDA dense and latent/SAINT runs, but not sparse MoE. |

Compiled kernels are cached by TorchInductor in `~/.cache/torchinductor`, so the
first run pays the full compilation cost and later runs only pay a short load
cost. Loop dropout can compile one graph per sampled recurrent depth; with the
default `--loops 2` that is at most two graphs.

## Verify a run is using CUDA

The trainer prints the resolved device and GPU before training:

```text
Device: cuda  Threads: 24  Lane: nogil  GPU: NVIDIA GeForce RTX 4060 Laptop GPU (7.7 GiB)
```

Then confirm the compile decision and the progress line:

```text
CUDA auto-compile: torch.compile enabled for this long dense/latent run; pass --no-compile to keep eager execution.
torch.compile enabled (mode=default, no CUDA graphs)
step  1000/1000 | ar ... | total ... | lr ... | tok/s ...
```

If an explicitly requested device is unavailable, `pick_device` prints the
interpreter lane, the torch version and the exact installer command before
falling back to CPU. A `Device: cpu` line with a GPU in the machine is therefore
a torch-build problem, not a Mariana setting.

The complete smoke check (5 steps, CPU-sized model, real checkpoint write) is:

```bash
python mariana.py train --fast --no-compile --device cuda \
  --ctx 64 --dim 64 --heads 4 --n-pre 1 --n-core 1 --n-post 1 --loops 1 \
  --batch 4 --steps 5 --eval-every 100 --no-gen \
  --checkpoint /tmp/mariana-cuda-smoke.pt
```

## Measured results

Hardware and software: NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB, sm_89),
driver 620.70.06, CPython 3.14.10 in the free-threaded lane, PyTorch
2.15.0+cu132, Triton 3.9. Model: the default dense ~9M-parameter configuration
(`dim 256`, 2 pre + 2 core × 2 loops + 2 post blocks), batch 16, context 256.

Protocol: `scripts/benchmark_training.py --device cuda --batch 16 --ctx 256
--dim 256 --steps 25 --warmup 10`, which measures the complete optimiser step
(corruption, forward, losses, backward, clipping, fused AdamW) on synthetic
batches. The laptop GPU throttles under load; repeat a measurement in one
process and compare within that run. Numbers below are one representative run
after the audit; a cooler run measured eager `fast` at 31.25 ms.

| Configuration | ms/step | byte-tokens/s | Peak CUDA memory |
| --- | ---: | ---: | ---: |
| Legacy two-pass, eager | 55.05 | 74,409 | 1,530 MiB |
| Sprint-DRV, eager | 28.29 | 144,800 | 828 MiB |
| Legacy, `--compile` | 37.11 | 110,375 | 1,127 MiB |
| Sprint-DRV, `--compile` | 17.56 | 233,248 | 620 MiB |

The first audit on the same GPU reported 42.4 ms/step legacy and 21.2 ms/step
Sprint-DRV with `--compile`; the current numbers include bucket-addressed adaLN
conditioning and, for dense Sprint-DRV, a single compiled objective that also
traces corruption, masks and losses. Compilation is now about **1.48×** the
eager legacy step and **1.61×** Sprint-DRV; versus the original pre-Sprint
trainer reported in [fast-training.md](fast-training.md), compiled Sprint-DRV is
about **7.8×** the throughput (legacy compiled about 3.7×), with roughly **60%
less peak memory** than the original trainer.

For latent/SAINT, the reproducible `--latent` benchmark profile (`dim 128`,
context 128, batch 8, 4 thoughts, 2 continuous slots, 1 refinement) measured
211.7 ms/step eager versus 126.6 ms/step compiled for Sprint-DRV (1.67×) and
243.2 versus 129.3 for legacy (1.88×), with identical loss.  The cached thought
steps grow their KV cache, so Inductor recompiles per shape until the recompile
budget is exhausted and then falls back to eager for novel shapes; that fallback
is still faster than disabling compilation for the whole run.  Reproduce with
`scripts/benchmark_training.py --device cuda --batch 8 --ctx 128 --dim 128
--latent --steps 20 --warmup 8 [--compile]`.

Sparse MoE is the exception.  Graph-breaking the grouped FFN keeps its CUDA
kernel, but whether the compiled backbone wins depends on depth: a separate
shallow 3-block profile measured 140.2 versus 156.4 ms/step compiled, while the
default deep MoE+SAINT profile measured 292.2 versus 273.3 (slower).  Auto-compilation
therefore stays off for every MoE run; `--compile` remains an explicit,
benchmark-first choice.

Two targeted checks:

- **FlashAttention causal path.** At context 1024, batch 4, a forward+backward
  causal pass took 40.5 ms with the explicit boolean mask and 35.1 ms with
  `causal_attn=True` (13.5% less). At context 256 the difference is within
  measurement noise; the flag is still free and is used everywhere a clean
  causal prefix is passed without a KV cache.
- **FlexAttention.** The eager fallback took 193 ms/step versus 34 ms for
  SDPA; compiled FlexAttention was 29.8 ms versus 24.6 ms for compiled SDPA at
  context 256. It remains an opt-in for hardware where its kernel wins.

### Why CUDA Graphs are not used

The audit captured the fast forward+backward in a CUDA graph and replayed it.
On the reference GPU the graph replay took 35.4 ms versus 36.1 ms eager, and
the full training step is GPU-kernel-bound (tracked CUDA kernel time accounts
for essentially the whole eager wall time), so graph launch savings do not
repay the loss of dynamic recurrent depth, per-row mask construction and random
corruption. `torch.compile` without CUDA graphs is the retained path.

### Rejected intra-GPU parallelism variants

- **Two-stream legacy passes.** Running the clean AR forward and the hybrid
  forward concurrently on two CUDA streams measured 68.6 ms versus 67.2 ms
  sequential on the reference GPU. Both passes already saturate the same SMs,
  so concurrency only adds stream waits.
- **Padded batched expert gradients.** Replacing the serial per-expert weight
  GEMMs with one padded `bmm` was up to 2× slower because the padding and
  scatter copies dominate. Per-expert GEMMs on separate CUDA streams were also
  slower at small routing sizes and within noise at the largest size, so the
  serial expert GEMMs are retained.
- **CUDA Graphs** are covered above; graph replay did not beat eager on the
  kernel-bound dense step.

## Fused kernels and the clean AR shortcut

Two optional Triton kernels live behind `mariana/kernels.py`:

- `fused_rope` rotates interleaved Q/K pairs in one kernel; the backward pass
  reuses it with the sine negated.
- `fused_swiglu` computes `silu(gate) * up` and both backward gradients in one
  pass each.

The Triton implementation is imported lazily from `mariana/kernels_triton.py`
and is only used for CUDA tensors outside `torch.compile` and ONNX export. Every
entry point returns `None` when the fast path does not apply, so the caller
keeps its portable PyTorch expression. Smaller tensors stay eager because the
launch overhead is larger than the saved traffic; CPU fp32 RoPE instead uses a
complex64 multiply, which is still several times faster than the slice form.
Set `MARIANA_DISABLE_FUSED_KERNELS=1` to force every fallback while benchmarking.

The CUDA kernels compute in fp32 internally. RoPE with fp32 tables and a bf16
activation matches the eager path bit-for-bit; the SwiGLU forward also matches
bf16 eager. Backward passes differ from eager only by bf16 rounding order.

Generation also specialises the clean AR path: when every `times` and `region`
entry is zero, the relative embeddings and the adaLN delta are exactly zero, so
`MarianaLM.forward(..., zero_conditioning=True)` skips both. This is a strict
identity, verified in `tests/test_model.py`. `/v1/chat/completions` and the CLI
already use it through `generate.py`, `latent.py` and `saint.py`.

## QuietAttention (softmax1)

`--quiet-attention` (or `Config.quiet_attention=True`) replaces the block
self-attention normaliser with

```
softmax1(s)_i = exp(s_i) / (1 + sum_j exp(s_j))
```

This is exactly vanilla softmax over one extra score of zero: `exp(0) = 1`
joins the denominator, and the matching value row of zeros leaves the numerator
unchanged. The kernel appends that null key/value per call, so no parameter is
added and every existing checkpoint keeps loading; the flag changes the
trained function and must be set for a fresh run (or a warm start via
`--init-from`). `--resume` keeps the checkpoint's choice and prints a notice
when it differs from the request.

The motivation is outlier suppression, not speed: plain softmax forces every
head to place weight on the visible tokens, so a head that wants to ignore its
input has to construct a large logit, which produces the massive activation
outliers that make post-training quantisation hard. With softmax1 such a head
simply sends the denominator to `1` and returns ~0. This is the argument in
[Evan Miller, "Attention Is Off By One"](https://www.evanmiller.org/attention-is-off-by-one.html)
and the Qualcomm "Quantizable Transformers" paper. The quantisation benefit is
a hypothesis until measured on a trained checkpoint; the implementation does
not claim it.

Systems behaviour:

- Clean causal prefill cannot use `is_causal=True`, because that flag
  cannot reserve the extra key column. The plain lower-triangular mask is
  materialised once per forward and shared by every block, and each block
  appends the null column when it calls SDPA. Decoding with `mask=None`
  needs no mask at all. SDPA still dispatches to its fused backends; only
  FlashAttention's no-mask variant is unavailable.
- FlexAttention stays usable: it already computes the logsumexp, so quiet
  output is `out * exp(lse)/(exp(lse)+1) = out * sigmoid(lse)` with no extra
  key column. This keeps the fused training kernel on CUDA.
- Fully masked rows return exactly zero instead of the NaN produced by a
  vanilla all-`-inf` softmax row.
- GGUF/LLaMA conversion rejects the checkpoint: llama.cpp runs plain softmax.
  ONNX export decomposes the sink into ordinary ops and is verified against
  the PyTorch graph by `tests/test_export.py`; raw safetensors keeps the
  weights unchanged.
- Scope is the transformer blocks' self-attention. SAINT's draft-only latent
  cross-attention is unchanged.

## Kernel-sweep measurements (December 2026)

Same hardware and software as the audit above. Protocol: alternating A/B runs
inside one process, `scripts/benchmark_training.py` for the standard step, and
CUDA-event timing for decode. The laptop GPU throttles, so treat the deltas as
representative rather than exact.

| Measurement | Fallback | Fused path | Speed-up |
| --- | ---: | ---: | ---: |
| Sprint-DRV dense step, batch 16, ctx 256 | 29.5 ms | 27.3 ms | 1.08x |
| Sprint-DRV SAINT step, batch 8, ctx 128 | 171.7 ms | 144.6 ms | 1.19x |
| AR decode, dim 384, 10 blocks | 9.3 ms/token | 8.2 ms/token | 1.13x |

Microbenchmarks at training tile sizes are larger: fused RoPE was about 6-8x
faster than the four-pass eager rotation (bf16, 0.5-1M elements), and fused
SwiGLU was about 3x faster at 2M elements and 8x at 8M under sustained load.
The standard `scripts/benchmark_training.py --device cuda --batch 16 --ctx 256
--dim 256 --steps 25 --warmup 10` run measured Sprint-DRV at 28.8-29.2 ms/step
with the fallbacks and 27.2 ms/step with the fused path, with identical loss
values.

## Current limits

- Training is single-device. There is no DDP/FSDP or multi-GPU gradient
  reduction in this tree.
- No FP8 or Transformer-Engine-specific kernels; bf16 autocast is the fast path.
- The grouped-MoE backward reads per-expert sizes back to the host once for its
  custom weight-gradient loop.  The forward no longer synchronises; MoE is off
  by default, and dense/latent training has no such read.
- FlexAttention and CUDA graphs are opt-in/excluded as described above, not
  silently substituted.
