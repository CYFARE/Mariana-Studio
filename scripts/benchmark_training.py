"""Compare legacy and Sprint-DRV training throughput on synthetic byte batches.

Example (from the repository root):
    python scripts/benchmark_training.py --device cuda --batch 16 --steps 12

No corpus, checkpoint, network, or test dependencies are required. Loss values
are intentionally irrelevant; this benchmark measures the complete train step.
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mariana.config import Config
from mariana.device import Amp, configure_training, empty_cache, pick_device
from mariana.model import MarianaLM
from mariana.train import compile_fast_objective, make_causal_mask, train_step


def build_config(mode: str, args) -> Config:
    cfg = Config(
        ctx_len=args.ctx, dim=args.dim, fast_train=mode == "fast",
        use_moe=args.moe,
    )
    if args.latent:
        # Small, representative SAINT profile: enough thoughts to exercise the
        # cached loop without making the benchmark dominated by its output length.
        cfg.use_latent = True
        cfg.latent_saint = True
        cfg.n_thoughts = 4
        cfg.latent_local_window = 8
        cfg.latent_continuous_slots = 2
        cfg.latent_refine_steps = 1
        cfg.latent_block_size = 2
        cfg.latent_min_thoughts = 1
    return cfg


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def run(mode: str, args, device):
    random.seed(1234)
    torch.manual_seed(1234)
    cfg = build_config(mode, args)
    model = MarianaLM(cfg).to(device)
    model.train()
    objective = None
    if args.compile:
        if mode == "fast" and not args.latent and not args.moe:
            objective = compile_fast_objective(model, cfg, device)
        if objective is None:
            model = torch.compile(model, mode="default")
    configure_training(device)
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-4, betas=(0.9, 0.95), fused=device.type == "cuda"
        )
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))
    amp = Amp(device)
    causal = make_causal_mask(cfg.ctx_len).to(device).unsqueeze(0).unsqueeze(0)
    batch = torch.randint(0, 256, (args.batch, cfg.ctx_len + 1), dtype=torch.uint8)
    if device.type == "cuda":
        batch = batch.pin_memory()
    p_causal = torch.zeros((), device=device) if objective is not None else 0.0

    def step():
        return train_step(
            model, batch, device, cfg, amp, causal, False, p_causal,
            1, True, optimizer, 0, args.steps, compiled_fast=objective,
        )

    for _ in range(args.warmup):
        step()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(args.steps):
        losses = step()
    synchronize(device)
    elapsed = time.perf_counter() - start
    seconds = elapsed / args.steps
    tokens = args.batch * cfg.ctx_len
    memory = (
        f" | peak {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB"
        if device.type == "cuda" else ""
    )
    label = mode + (
        "+moe" if args.moe else ""
    ) + ("+saint" if args.latent else "") + ("+compile" if args.compile else "")
    print(
        f"{label:13s} | {seconds * 1000:7.2f} ms/step | "
        f"{tokens / seconds:10.0f} byte-tokens/s{memory} | "
        f"loss {float(losses['total']):.3f}"
    )
    # Drop the graph references before returning the cached blocks to the driver.
    model = optimizer = amp = causal = batch = losses = None
    gc.collect()
    empty_cache(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--ctx", type=int, default=256)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--compile", action="store_true", help="compile the model with Inductor")
    parser.add_argument("--moe", action="store_true", help="enable sparse-MoE FFN layers")
    parser.add_argument("--latent", action="store_true", help="enable the small SAINT profile")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    device = pick_device(args.device)
    profile_parts = [
        name for name, enabled in (
            ("moe", args.moe), ("saint", args.latent), ("compile", args.compile),
        ) if enabled
    ]
    profile = " | " + ", ".join(profile_parts) if profile_parts else ""
    print(
        f"Device: {device} | batch {args.batch} | ctx {args.ctx} | dim {args.dim}{profile}"
    )
    for mode in ("legacy", "fast"):
        run(mode, args, device)


if __name__ == "__main__":
    main()
