# Sprint-DRV: fast training on a limited GPU

> **Whitepaper:** [Sprint-DRV](whitepapers/sprint-drv.md) covers the mask
> identity, the shared objective, the systems work, the measurements, and the
> tradeoffs in full. This page is the practical runbook.

Sprint-DRV is a training-architecture change, not a new checkpoint weight format.
Enable it with `python -m mariana train --fast`. Old checkpoints default to the
legacy objective; either mode can resume the same weights.

## Why this design

The original trainer performs a clean full-sequence AR forward and a second
hybrid diffusion forward. That duplicates most backbone FLOPs and activations.
For a 256-byte context, replacing attention with an exotic linear-time module
would not address this duplication: the small model's projections, SwiGLU,
losses, host work, and kernel launches are also substantial.

These research directions were evaluated:

- **Byte Latent Transformer / Hourglass / MEGABYTE:** patching reduces expensive
  global sequence lengths and is attractive for long byte streams. At Mariana's
  short context it also adds local encoder/decoder work and a different AR
  runtime/export path. BLT itself notes that FFNs, not just attention, dominate
  at scale. Fixed patching was therefore not a good minimal-change fit here.
- **PaLM parallel attention+FFN blocks:** reported to be about 15% faster at
  large scale by fusing input projections. A parallel block is not a vanilla
  sequential LLaMA block, so adopting it would invalidate Mariana's GGUF
  conversion. A fused-SwiGLU-only prototype showed no material gain on the
  development GPU and was not retained.
- **Shared-trunk supervision:** the hybrid batch already contains a clean,
  causal, time-zero prefix. Its logits are exact AR conditionals, so the second
  clean pass is unnecessary at those positions. This gives the largest speedup
  without changing model weights, inference, or export.

References:

- Byte Latent Transformer: https://arxiv.org/abs/2412.09871
- Hourglass Transformers: https://aclanthology.org/2022.findings-naacl.117/
- MEGABYTE: https://arxiv.org/abs/2305.07185
- PaLM parallel layers: https://arxiv.org/abs/2204.02311

## Sprint-DRV objective

For cutoff `k`, positions `i < k` have clean inputs, `time=0`, `region=0`, and a
strictly causal mask. Draft-only bidirectional attention begins at rows `i >= k`
and cannot change earlier rows. Consequently:

```
H_hybrid[i] == H_clean_AR[i]        for every i < k
```

One hybrid forward therefore supplies:

- **AR cross-entropy** on clean-prefix next-byte targets;
- **diffusion cross-entropy** on corrupted draft positions (one shared
  fixed-shape CE with AR, followed by masked reductions);
- **verifier BCE** on draft positions;
- **MTP cross-entropy** on exact causal prefix hidden states;
- **MoE load balancing**, when enabled.

Random cutoffs move the AR/diffusion boundary. Sprint-DRV also permits `k=L`,
which creates a fully clean causal batch and gives the final byte AR coverage.
Empty-draft diffusion and verifier losses are zero-safe.

`L_align` is reported as zero in fast mode. Its full-sequence clean teacher
logits in the draft region would require the second pass that Sprint-DRV removes.
Use `--legacy` when that objective is more important than throughput, or do most
pretraining with `--fast` and a shorter `--legacy` fine-tune for speculative
acceptance. Fast validation AR is prefix-weighted and is not numerically
comparable to legacy full-sequence validation AR.

With SAINT latent training, the same hybrid forward also receives thought memory
through draft-only cross-attention. The clean prefix is masked out of that
sublayer, so its exact-AR property is unchanged. SAINT encoding and compressed
decoding are additional passes and are not included in the dense benchmark below.

## Systems changes (math-preserving)

- Native fused `RMSNorm` (explicit form retained during ONNX export).
- RoPE cosine/sine computed once per model forward and shared by Q, K, and all
  blocks, instead of recomputed twice per block.
- Time-bucket adaLN conditioning: the time MLP runs over the small
  `n_time_buckets` table and each block projects that table once per forward,
  then embeds the result per token. This replaces token-sized `dim -> 6*dim`
  GEMMs (and their backward passes) with a lookup; bucket 0 remains the exact
  zero identity. Both Sprint-DRV and legacy benefit.
- Vectorized corruption and mask construction directly on the training device.
- Clean causal passes (the legacy AR teacher, generation prefill and the latent
  summaries) use `causal_attn=True` instead of a materialised mask, so SDPA can
  launch the fused FlashAttention kernel. The hybrid AR/diffusion pass keeps
  the equivalent memory-efficient SDPA mask.
- adaLN modulation and residual gating use `addcmul`; SwiGLU uses an in-place
  SiLU. These remove full-size elementwise temporaries from every block.
- FlexAttention (`--flex`) builds the same per-row block mask, including the
  early-training causal-only annealing rows. It is only selected with
  `torch.compile` (the eager fallback materialises the score matrix and is
  several times slower than SDPA) and when the head size is at least 16;
  otherwise the equivalent SDPA masks are used with a message.
- Long dense or latent/SAINT CUDA runs enable `torch.compile` automatically
  (1000+ steps); `--no-compile` keeps eager execution and `--compile` forces it.
  For dense Sprint-DRV the compiled unit is the objective: corruption, mask
  construction, forward and losses are traced as one graph, AOTAutograd compiles
  the matching backward, and the mask-annealing threshold is a device scalar so
  the graph does not recompile each step. Latent/SAINT, MoE, CF-LoopT and Flex
  retain the compiled-model path. Sparse-MoE runs stay eager because the grouped
  kernel and custom autograd cannot be traced.
- Pinned CUDA batches and nonblocking host-to-device transfer.
- Fixed-shape losses without variable-sized boolean indexing; a single CE
  computes both AR and diffusion terms.
- Detached metrics accumulated on-device; the scalar non-finite-gradient guard
  reads one value per optimizer step, and logging synchronizes once per interval.
- Corpus byte buffer released after constructing its uint8 dataset rows.

These changes also accelerate the legacy objective. No parameter names or state
dict layouts changed.

## Measured on a development GPU

Hardware/software: an 8 GB consumer laptop GPU, BF16, PyTorch 2.13+cu130, default
dense 9M-parameter model, batch 16, context 256. Figures are complete training steps:
corruption, forward, losses, backward, gradient clipping, and fused AdamW.
Synthetic batches avoid data-download and disk variance.

| Version | ms/step | byte-tokens/s | peak CUDA memory |
| --- | ---: | ---: | ---: |
| Original trainer (initial measurement) | 136.4 | 30,024 | 1,645 MiB |
| Optimized legacy two-pass | 65.02 | 62,997 | 1,482 MiB |
| Sprint-DRV `--fast` | 30.38 | 134,835 | 819 MiB |
| Sprint-DRV `--fast --compile` | 24.51 | 167,132 | 641 MiB |

Thus eager Sprint-DRV is **4.49×** the original throughput; adding compilation
for a long run reaches **5.57×** and uses about **61% less peak memory**.
Compilation has startup cost and should be amortised over a long run. Batch 32
was also measured but did not beat batch 16 after the fixed-shape loss change.
These are throughput measurements,
not a claim of identical sample efficiency or final quality. A later audit on
PyTorch 2.15.0+cu132 re-measured 42.4 ms/step legacy and 21.2 ms/step
Sprint-DRV with `--compile` on the same GPU class; after adding bucket-addressed
conditioning and the single compiled Sprint-DRV objective, the same GPU measured
17.56 ms/step Sprint-DRV `--compile` (233,248 byte-tokens/s, 620 MiB peak) and
37.11 ms/step legacy `--compile`; see [cuda-training.md](cuda-training.md) for
the protocol, kernel-level checks and why CUDA Graphs and eager FlexAttention
are not used. Re-run:

```bash
python scripts/benchmark_training.py --device cuda --batch 16 --steps 25 --warmup 10 --compile
```

## Usage

```bash
python -m mariana train --fast --compile \
  --data trained-model/teacher-corpus.txt \
  --checkpoint trained-model/mariana-fast.pt \
  --batch 16 --ctx 256 --steps 5000 --no-gen --device cuda

# Resume the same weights with the full-sequence alignment objective.
python -m mariana train --legacy --resume \
  --data trained-model/teacher-corpus.txt \
  --checkpoint trained-model/mariana-fast.pt \
  --steps 5500 --no-gen --device cuda
```

`--steps` remains the target total optimizer step, not an increment.

## Grouped MoE + SAINT kernels

MoE uses exact top-k grouped CUDA GEMMs in AMP, with a custom autograd backward
because this torch build's `_grouped_mm` backward fails. Gate and up projections
are concatenated into one grouped GEMM and cached by parameter version until the
next optimizer update. The forward no longer reads the expert sizes back to the
host; that one read happens in the custom weight-gradient backward. Routing,
expert weights, outputs, and objectives are unchanged; bf16 and fp16 tests
compare outputs and all gradients with the reference implementation. CPU and
fp32 execution retain the reference path; `torch.compile` keeps the grouped FFN
eager through a graph break so the custom autograd is not traced. Use
`--no-grouped-moe` to force that reference path explicitly.

Sparse-MoE runs keep auto-compilation off, with or without SAINT: the grouped
CUDA kernel and its custom autograd cannot be traced, so explicit `--compile`
graph-breaks the MoE FFN.  The net result is architecture-dependent — a
separate shallow 3-block profile measured 140.2 versus 156.4 ms/step compiled,
while the default deep MoE+SAINT profile measured 292.2 versus 273.3 ms/step
(slower).  Dense and
latent/SAINT runs do compile.  SAINT's cached thought steps recompile per
dynamic shape until the Inductor budget is exhausted and then fall back to
eager; the compiled run still measured about 1.67–1.88× faster than eager in
the December 2026 audit.  See [cuda-training.md](cuda-training.md).

Measured on an 8 GB consumer laptop GPU with the 110.22M MoE + SAINT model,
dim 512, context 512, natural Sprint batches and varied Legacy curricula,
including backward and the optimizer step:

| Configuration | Reference | Grouped + fused gate/up | Change | Peak grouped memory |
| --- | ---: | ---: | ---: | ---: |
| Sprint-DRV, batch 4 | 0.741 s/step | 0.480 s/step | 35% less time (1.54×) | 6.20 GiB |
| Legacy DRV, batch 2 | 0.724 s/step | 0.625 s/step | 14% less time (1.16×) | 5.60 GiB |

These are local step-time measurements, not a claim of final model quality or
throughput on another GPU. Numerical parity tests and multi-step memory checks
are the correctness/safety checks; use the same reference-vs-grouped benchmark
before enabling it on a different backend.
