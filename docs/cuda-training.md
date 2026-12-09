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
| Matmuls | bf16 autocast (fp16 with `GradScaler` only when bf16 is unavailable), TF32 for the remaining fp32 work. |
| Norm / activations | Native fused `F.rms_norm`; in-place SiLU in SwiGLU; `addcmul` for adaLN modulation and residual gating. |
| RoPE | Cosine/sine tables computed once per forward and shared by Q, K and every block. |
| Attention | Clean causal passes pass `causal_attn=True`, so SDPA can launch the fused FlashAttention kernel with `is_causal=True` and no `(B,1,L,L)` mask. The hybrid AR/diffusion pass uses the equivalent memory-efficient SDPA mask. |
| Losses | Fixed-shape cross-entropies and masked reductions; detached metrics accumulate on device and synchronise once per logging interval. |
| Optimiser | Fused AdamW on CUDA, `set_to_none=True` gradient reset, one non-finite-gradient read per optimiser step. |
| MoE | Optional grouped CUDA AMP GEMMs with fused gate/up projections; reference kernels on CPU/fp32. `torch.compile` graph-breaks the grouped FFN so its custom autograd stays eager while the rest of the model compiles. |
| Compilation | `torch.compile` on CUDA for long dense runs (see below). |

`--flex` is available, but FlexAttention is only selected together with
`torch.compile`. Without compilation PyTorch uses an unfused reference
implementation that materialises the score matrix; in this audit it was more
than five times slower than SDPA, so the trainer now declines the request and
prints the reason.

## Defaults and flags

| Situation | Behaviour |
| --- | --- |
| `python mariana.py train --device cuda` | CUDA selected; bf16 autocast; TF32/high fp32 policy; fused SDPA backends enabled; fused AdamW. |
| Dense or latent/SAINT CUDA run of 1000+ optimiser steps | `torch.compile` is enabled automatically. `--compile` forces it, `--no-compile` forces eager. |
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
| Legacy two-pass, eager | 66.3 | 61,799 | 1,660 MiB |
| Sprint-DRV, eager | 33.1 | 123,698 | 909 MiB |
| Legacy, `--compile` | 42.4 | 96,537 | 1,239 MiB |
| Sprint-DRV, `--compile` | 21.2 | 193,543 | 675 MiB |

Compilation is therefore about **1.56×** the eager step for both objectives:
3.2× for legacy and 6.4× for Sprint-DRV versus the original pre-Sprint trainer
reported in [fast-training.md](fast-training.md), while using about **25% less
peak memory**.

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

## Current limits

- Training is single-device. There is no DDP/FSDP or multi-GPU gradient
  reduction in this tree.
- No FP8 or Transformer-Engine-specific kernels; bf16 autocast is the fast path.
- The grouped-MoE backward reads per-expert sizes back to the host once for its
  custom weight-gradient loop.  The forward no longer synchronises; MoE is off
  by default, and dense/latent training has no such read.
- FlexAttention and CUDA graphs are opt-in/excluded as described above, not
  silently substituted.
