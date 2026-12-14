"""Inference: iterative Draft -> Refine -> Verify loop with speculative acceptance.

Upgrades over the original:

* **Lossless speculative sampling** -- each draft token d is verified against
  the AR conditional *at its own position* and accepted with
  ``min(1, p_AR(d) / q_draft(d))``; rejected positions are resampled from the
  residual distribution ``relu(p_AR - q_draft)``.  This preserves the exact
  AR sampling distribution while committing accepted tokens in bulk.
* **Adaptive draft length** -- N grows with the rolling acceptance rate and
  shrinks when the verifier is uncertain (the "speed law" from
  ``architecture.txt``: tokens/step ~ acceptance x N, so optimise both).
* **Verifier-consensus early exit** -- refinement stops as soon as every
  position is unmasked and the verifier agrees, saving diffusion steps.
* **SAINT-conditioned drafting** -- diffusion drafts may cross-attend to private
  thought memory, while AR verification remains unconditioned and lossless.
* **Entropy-ordered unmasking** with nucleus sampling (kept, now block aware).
* Device-agnostic autocast (CUDA/XPU/MPS bf16, fp32 CPU fallback).
"""

from __future__ import annotations

import contextlib
import time

import torch
import torch.nn.functional as F

from .config import Config
from .device import configure_inference
from .model import GrowingKVCache


def sample_logits(logits, temperature=0.9, top_p=0.95, greedy=False, banned=None):
    if banned is not None:
        logits = logits.clone()
        logits[..., banned] = float("-inf")
    if greedy:
        return logits.argmax(-1), None
    logits = logits / max(temperature, 1e-6)
    probs = F.softmax(logits, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_i = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_p, dim=-1)
        remove = cum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        probs = probs.scatter(-1, sorted_i, sorted_p.masked_fill(remove, 0.0))
        probs = probs / probs.sum(-1, keepdim=True)
    tok = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1).view(
        probs.shape[:-1]
    )
    return tok, probs


def _autocast(device):
    device = torch.device(device) if isinstance(device, str) else device
    enabled = device.type in ("cuda", "xpu", "mps")
    if not enabled:
        # A disabled autocast context still saves and restores thread-local
        # state on every call; the CPU path can skip it entirely.
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True)


def _accept_draft_block(ar_logits, draft_tokens, draft_probs, temperature, banned):
    """Lossless speculative acceptance for one draft block, vectorised.

    ``ar_logits`` is ``(1, n, vocab)`` with the target conditional for every
    draft position, ``draft_tokens`` is ``(n,)`` and ``draft_probs`` is
    ``(n, vocab)`` holding the draft distribution ``q``.  Returns
    ``(commit_tokens, accepted_count, rejected)``: the draft prefix accepted
    before the first rejection plus one residual sample at that position.

    One batched softmax and one random draw per position replace a Python loop
    that synchronised the device twice per draft token.  The decision remains
    sequential in meaning: only the prefix before the first rejection commits.
    """
    p = F.softmax(ar_logits / max(temperature, 1e-6), dim=-1)
    p[..., banned] = 0.0
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-9)
    count = draft_tokens.shape[0]
    q = draft_probs[:count]
    q_tok = q.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
    p_tok = p[0].gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
    accept = torch.minimum(torch.ones_like(p_tok), p_tok / q_tok.clamp_min(1e-9))
    draw = torch.rand(count, device=draft_tokens.device)
    accepted = (
        (draw < accept)
        & (q_tok > 0.0)
        & (draft_tokens != banned[0])
        & (draft_tokens != banned[1])
    )
    rejected_mask = ~accepted
    if not bool(rejected_mask.any().item()):
        return draft_tokens.tolist(), count, False
    first = int(rejected_mask.nonzero(as_tuple=True)[0][0].item())
    commit = draft_tokens[:first].tolist()
    residual = (p[0, first] - q[first]).clamp_min(0.0)
    if residual.sum() < 1e-9:
        residual = p[0, first]
    residual = residual / residual.sum()
    commit.append(int(torch.multinomial(residual, num_samples=1).item()))
    return commit, first, True


def _canonical_prompt(prompt_bytes, cfg: Config, max_new_tokens: int):
    limit = cfg.ctx_len - max_new_tokens - 8
    if cfg.use_latent and cfg.latent_saint:
        limit = min(limit, cfg.ctx_len - cfg.n_thoughts - 8)
    return bytes(prompt_bytes[-max(1, limit):])


def prefill(model, tokens, device, cfg: Config, grow_cache: bool = False):
    B, T = tokens.shape
    times = torch.zeros(B, T, dtype=torch.long, device=device)
    region = torch.zeros(B, T, dtype=torch.long, device=device)
    with _autocast(device):
        # The prompt is a clean causal prefix. Passing the flag instead of a
        # materialised mask lets SDPA use the fused FlashAttention kernel; the
        # returned KV cache is identical either way.
        logits, _, extras = model(
            tokens, times, region, None, return_kv=True, causal_attn=True,
            grow_cache=grow_cache, need_verify=False, zero_conditioning=True,
        )
    return logits[:, -1, :], extras["kv"]


@torch.inference_mode()
def draft_refine_verify(
    model,
    prompt_bytes,
    max_new_tokens: int = 200,
    draft_len: int | None = None,
    n_steps: int = 2,
    temperature: float = 0.9,
    top_p: float = 0.95,
    device="cpu",
    cfg: Config = None,
    adaptive_draft: bool = True,
    draft_temperature: float | None = None,
    latent_memory=None,
    latent_memory_mask=None,
):
    """draft_temperature: sampling temperature for the diffusion draft.
    ``None`` -> match the target ``temperature``; ``0`` -> greedy drafting
    (usually much higher acceptance; output stays lossless thanks to the
    residual-rejection sampling against the AR head)."""
    model.eval()
    device = torch.device(device) if isinstance(device, str) else device
    configure_inference(device)
    ctx = cfg.ctx_len
    n_steps = int(n_steps)
    max_new_tokens = int(max_new_tokens)
    draft_len = None if draft_len is None else int(draft_len)
    if n_steps < 1:
        raise ValueError(
            "n_steps must be at least 1: the draft block is produced by the "
            "first refinement pass; use --refine-steps 1 or more"
        )
    prompt = _canonical_prompt(prompt_bytes, cfg, max_new_tokens)
    if (
        latent_memory is None and cfg.use_latent and cfg.latent_saint
        and cfg.latent_diffusion
    ):
        from .saint import prompt_memory

        latent_memory, latent_memory_mask, _, _ = prompt_memory(
            model, prompt, cfg, device
        )
    if draft_len is None:
        draft_len = cfg.block_size
    dt_temp = temperature if draft_temperature is None else draft_temperature
    banned = [cfg.bos_token, cfg.mask_token]

    def _draft_sample(logits_rows):
        """Return ``(tokens, q_distributions)`` for one or more draft rows."""
        if dt_temp <= 0.0:  # greedy: q is a point mass at each argmax
            lg = logits_rows.float().clone()
            lg[..., banned] = float("-inf")
            tok = lg.argmax(dim=-1)
            probs = torch.zeros_like(lg)
            probs.scatter_(-1, tok.unsqueeze(-1), 1.0)
            return tok, probs
        tok, probs = sample_logits(logits_rows, dt_temp, top_p, banned=banned)
        return tok, probs.float()
    draft_len_min, draft_len_max = 4, min(2 * cfg.block_size, ctx // 4)

    output = [cfg.bos_token] + list(prompt)
    accepted_total = 0
    drafted_total = 0
    rolling_accept = 0.5
    t0 = time.time()

    tokens = torch.tensor([output], dtype=torch.long, device=device)
    pending, kv_cache = prefill(model, tokens, device, cfg, grow_cache=True)
    # Both repair forwards below reuse these small tensors; allocating them per
    # block only creates launch overhead on the hot decoding path.
    t_single = torch.zeros((1, 1), dtype=torch.long, device=device)
    r_single = torch.zeros((1, 1), dtype=torch.long, device=device)
    token_single = torch.zeros((1, 1), dtype=torch.long, device=device)
    mask_row = torch.ones((1, 1, 1, ctx), dtype=torch.bool, device=device)

    while len(output) - 1 - len(prompt) < max_new_tokens:
        start = len(output)
        end = min(start + draft_len, ctx)
        if start >= ctx - 1 or end - start < 2:
            break
        draft_len_real = end - start

        # --- A. Draft: all-MASK block, bidirectional within the block -------
        draft = torch.full(
            (1, draft_len_real), cfg.mask_token, dtype=torch.long, device=device
        )
        # A boolean mask and an integer count replace the Python list that was
        # scanned per position in every step.  Mask updates stay on-device and
        # the refinement loop performs O(steps) synchronisations instead of
        # O(tokens) synchronisations per step.
        remaining = torch.ones(draft_len_real, dtype=torch.bool, device=device)
        n_remaining = draft_len_real
        committed = torch.full(
            (1, draft_len_real), cfg.mask_token, dtype=torch.long, device=device
        )
        # per-position draft distributions q(d) for speculative sampling
        draft_probs = torch.zeros(
            1, draft_len_real, cfg.vocab_size, dtype=torch.float32, device=device
        )

        # --- B. Refine: decreasing noise schedule + verifier remasking ------
        for step in range(n_steps):
            frac = (step + 1) / n_steps
            bucket = max(1, int((1 - frac) * (cfg.n_time_buckets - 1)))
            t_block = torch.full(
                (1, draft_len_real), bucket, dtype=torch.long, device=device
            )
            r_block = torch.ones((1, draft_len_real), dtype=torch.long, device=device)

            # All prefix and draft keys are valid here, so the previous
            # all-true mask is exactly no mask; this keeps SDPA fused.

            with _autocast(device):
                logits_d, verify_d, _ = model(
                    draft, t_block, r_block, None, kv_cache=kv_cache,
                    latent_memory=latent_memory,
                    latent_memory_mask=latent_memory_mask,
                )
            logits_d = logits_d[:, -draft_len_real:]
            verify_d = verify_d[:, -draft_len_real:]

            target_unmask = max(1, int(n_remaining * frac))
            if n_remaining > 0:
                logp = F.log_softmax(logits_d / max(dt_temp, 1e-6), dim=-1)
                conf = logp[0].max(dim=-1).values
                conf = torch.where(remaining, conf, torch.full_like(conf, -1e9))
                count = min(target_unmask, n_remaining)
                topk_idx = torch.topk(conf, count).indices
                # One batched sample for every position unmasked in this step.
                tok, q = _draft_sample(logits_d[0, topk_idx])
                committed[0, topk_idx] = tok
                draft[0, topk_idx] = tok
                draft_probs[0, topk_idx] = q
                remaining[topk_idx] = False
                n_remaining -= count

            # verifier consensus early exit: everything committed + trusted
            if n_remaining == 0:
                min_conf = torch.sigmoid(verify_d[0]).min().item()
                if min_conf > 0.9:
                    break
            # re-noise low-confidence committed tokens for the next step
            elif step < n_steps - 1:
                low = torch.sigmoid(verify_d[0, :]) < 0.1
                renoise = low & ~remaining
                n_renoise = int(renoise.sum().item())
                if n_renoise:
                    draft[0, renoise] = cfg.mask_token
                    remaining |= renoise
                    n_remaining += n_renoise

        # fill any positions the refinement left masked
        if n_remaining:
            fill_idx = remaining.nonzero(as_tuple=True)[0]
            tok, q = _draft_sample(logits_d[0, fill_idx])
            committed[0, fill_idx] = tok
            draft_probs[0, fill_idx] = q

        # --- C/D. Verify: single-pass parallel speculative sampling ----------
        # One causal forward over the whole draft block yields the AR
        # distribution at every draft position at once; accepted tokens reuse
        # the block's KV entries, and only the first rejection needs one
        # repair forward.  ``pending`` is the AR distribution for the first
        # draft position (from prefill or the previous block).
        draft_tokens = committed[0].tolist()
        n = len(draft_tokens)
        drafted_total += n

        dt = torch.tensor([draft_tokens], dtype=torch.long, device=device)
        zeros_tn = torch.zeros((1, n), dtype=torch.long, device=device)
        vmask = torch.ones(1, 1, n, start + n, dtype=torch.bool, device=device)
        vmask[0, 0, :, start:] = torch.tril(
            torch.ones(n, n, dtype=torch.bool, device=device)
        )
        with _autocast(device):
            vlogits, _, vextras = model(
                dt, zeros_tn, zeros_tn, vmask, kv_cache=kv_cache, return_kv=True,
                need_verify=False, zero_conditioning=True,
            )
        block_kv = vextras["kv"]

        # One softmax over the whole block and one random draw per position
        # replace per-token device synchronisations; the accepted prefix and
        # the first-rejection resample are unchanged.
        remaining_new = max_new_tokens - (len(output) - 1 - len(prompt))
        limit = min(n, ctx - start, remaining_new)
        ar_logits = torch.cat(
            (pending.unsqueeze(1), vlogits[:, : max(0, limit - 1)]), dim=1
        )[:, :limit]
        commit_toks, accepted_count, rejected = _accept_draft_block(
            ar_logits, committed[0, :limit], draft_probs[0, :limit],
            temperature, banned,
        )

        output.extend(commit_toks)
        m = len(commit_toks)
        accepted = accepted_count
        accepted_total += accepted

        def _truncate(kv, length):
            if isinstance(kv, GrowingKVCache):
                kv.truncate(length)
                return kv
            return [(k[:, :, :length], v[:, :, :length]) for k, v in kv]

        if not rejected:
            # everything committed: block KV entries are exact
            kv_cache = _truncate(block_kv, start + m)
            pending = vlogits[:, m - 1]
        else:
            # keep KV for the accepted prefix; the resampled token differs
            # from the draft, so it needs one repair forward
            kv_cache = _truncate(block_kv, start + m - 1)
            token_single[0, 0] = commit_toks[-1]
            mask_causal = mask_row[:, :, :, :start + m]
            with _autocast(device):
                logits_next, _, extras = model(
                    token_single, t_single, r_single, mask_causal,
                    kv_cache=kv_cache, return_kv=True, need_verify=False,
                    zero_conditioning=True,
                )
            kv_cache = extras["kv"]
            pending = logits_next[:, -1, :]

        # adaptive draft length: follow the rolling acceptance rate
        if adaptive_draft and drafted_total > 0:
            rate = accepted / max(draft_len_real, 1)
            rolling_accept = 0.7 * rolling_accept + 0.3 * rate
            if rolling_accept > 0.8 and draft_len < draft_len_max:
                draft_len = min(draft_len + 4, draft_len_max)
            elif rolling_accept < 0.4 and draft_len > draft_len_min:
                draft_len = max(draft_len - 4, draft_len_min)

    elapsed = time.time() - t0
    gen_bytes = bytes(output[1:])  # strip BOS
    return (
        gen_bytes,
        accepted_total / max(drafted_total, 1),
        len(output) / max(elapsed, 1e-6),
        elapsed,
    )


@torch.inference_mode()
def ar_generate(
    model,
    prompt_bytes,
    max_new_tokens: int = 200,
    temperature: float = 0.9,
    top_p: float = 0.95,
    device="cpu",
    cfg: Config = None,
):
    """Plain autoregressive baseline (what the exported GGUF/ONNX model does)."""
    model.eval()
    device = torch.device(device) if isinstance(device, str) else device
    configure_inference(device)
    max_new_tokens = int(max_new_tokens)
    prompt = _canonical_prompt(prompt_bytes, cfg, max_new_tokens)
    output = [cfg.bos_token] + list(prompt)
    tokens = torch.tensor([output], dtype=torch.long, device=device)
    last_logits, kv_cache = prefill(model, tokens, device, cfg, grow_cache=True)
    # One reusable 1x1 tensor: a fresh allocation per token adds dispatch
    # overhead without changing the model input.
    token_single = torch.zeros((1, 1), dtype=torch.long, device=device)
    t_single = torch.zeros((1, 1), dtype=torch.long, device=device)
    r_single = torch.zeros((1, 1), dtype=torch.long, device=device)

    t0 = time.time()
    for _ in range(max_new_tokens):
        tok, _ = sample_logits(
            last_logits, temperature, top_p,
            banned=[cfg.bos_token, cfg.mask_token],
        )
        tok = tok.item()
        output.append(tok)
        if len(output) >= cfg.ctx_len:
            break
        token_single[0, 0] = tok
        with _autocast(device):
            logits, _, extras = model(
                token_single, t_single, r_single, None,
                kv_cache=kv_cache, return_kv=True, need_verify=False,
                zero_conditioning=True,
            )
        kv_cache = extras["kv"]
        last_logits = logits[:, -1, :]
    elapsed = time.time() - t0
    return bytes(output[1:]), len(output) / max(elapsed, 1e-6), elapsed
