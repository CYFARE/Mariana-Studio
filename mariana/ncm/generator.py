from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NCMConfig
from .layers import (
    HAS_FLEX, Block, RMSNorm, ZeroConv, is_compiling, resize, sample_logits,
)
from .tokenizer import MultiscaleTokenizer, masked_ce


class CodebookHead(nn.Module):
    def __init__(self, dim: int, latent_dim: int, codebook_size: int, mode: str = "distance"):
        super().__init__()
        self.mode = mode
        self.proj = nn.Linear(dim, latent_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(codebook_size))
        initial_scale = 0.0 if mode == "distance" else math.log(16.0)
        self.log_scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, x, codebook, entries_sq=None, scale=None):
        projected = self.proj(x).float()
        entries = codebook.float()
        if self.mode == "distance":
            if entries_sq is None:
                entries_sq = entries.square().sum(-1)
            if scale is None:
                scale = entries_sq.mean().clamp_min(1e-12)
            logits = (2.0 * projected @ entries.T - entries_sq) / scale
            return logits * self.log_scale.exp() + self.bias
        projected = F.normalize(projected, dim=-1, eps=1e-6)
        entries = F.normalize(entries, dim=-1, eps=1e-6)
        scale = self.log_scale.clamp(-2.3, 4.6).exp()
        return (projected @ entries.T) * scale + self.bias


class NCMGenerator(nn.Module):
    def __init__(self, tokenizer: MultiscaleTokenizer, cfg: NCMConfig):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.tokenizer.eval()
        for parameter in self.tokenizer.parameters():
            parameter.requires_grad_(False)
        self.prompt_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.latent_proj = nn.Linear(cfg.latent_dim, cfg.dim, bias=False)
        self.level_embedding = nn.Embedding(cfg.n_levels, cfg.dim)
        self.queries = nn.Parameter(torch.empty(1, cfg.levels[0], cfg.latent_dim))
        nn.init.normal_(self.queries, std=0.02)
        lengths = torch.tensor(cfg.levels, dtype=torch.float32)
        weights = lengths ** (1.0 - cfg.level_alpha)
        self.register_buffer("level_weights", weights / weights.sum(), persistent=False)
        self.input_refiners = nn.ModuleList([
            ZeroConv(cfg.latent_dim) for _ in range(cfg.n_levels)
        ])
        self.blocks = nn.ModuleList([
            Block(
                cfg.dim, cfg.n_heads, cfg.mlp_mult, cfg.dropout, cfg.rope_base,
                residual_layers=cfg.generator_layers,
            )
            for _ in range(cfg.generator_layers)
        ])
        self.norm = RMSNorm(cfg.dim)
        self.heads = nn.ModuleList([
            CodebookHead(cfg.dim, cfg.latent_dim, cfg.codebook_size, cfg.codebook_head)
            for _ in range(cfg.n_levels)
        ])
        self.register_buffer(
            "codebook_entries_sq",
            torch.empty(cfg.n_levels, cfg.codebook_size), persistent=False,
        )
        self.register_buffer("codebook_scales", torch.empty(cfg.n_levels), persistent=False)
        self._refresh_codebook_stats()
        chunks, target_positions = self._target_layout(cfg.prefix_len)
        self.level_chunks = tuple(chunks)
        sequence_positions = torch.cat((
            torch.arange(cfg.prefix_len), *target_positions,
        ))
        self.register_buffer("sequence_positions", sequence_positions, persistent=False)
        total_length = cfg.prefix_len + sum(cfg.levels)
        attention_mask = torch.zeros(1, 1, total_length, total_length, dtype=torch.bool)
        attention_mask[:, :, :cfg.prefix_len, :cfg.prefix_len] = True
        for start, end in chunks:
            attention_mask[:, :, start:end, :cfg.prefix_len] = True
            attention_mask[:, :, start:end, start:end] = True
        self.register_buffer("attention_mask", attention_mask, persistent=False)
        self.register_buffer(
            "level_ids",
            torch.repeat_interleave(torch.arange(cfg.n_levels), torch.tensor(cfg.levels)),
            persistent=False,
        )
        fractions = torch.tensor([
            1.0 - 0.5 * level / max(cfg.n_levels - 1, 1)
            for level in range(cfg.n_levels)
        ])
        self.register_buffer(
            "corruption_fractions",
            torch.repeat_interleave(fractions, torch.tensor(cfg.levels)),
            persistent=False,
        )
        self.use_flex = False
        self.flex_block_mask = None
        self._prompt_cache = None

    @torch.no_grad()
    def _refresh_codebook_stats(self):
        entries_sq = torch.stack([
            embedding.weight.float().square().sum(-1)
            for embedding in self.tokenizer.quantizer.embeddings
        ])
        self.codebook_entries_sq.copy_(entries_sq)
        self.codebook_scales.copy_(entries_sq.mean(dim=1).clamp_min(1e-12))

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        self._refresh_codebook_stats()
        return result

    def enable_flex(self, device, block_size: int = 128):
        if not HAS_FLEX:
            raise RuntimeError("FlexAttention requires a PyTorch build with flex_attention support")
        head_dim = self.cfg.dim // self.cfg.n_heads
        if head_dim < 16:
            raise ValueError(
                f"FlexAttention requires attention head dimension >= 16; got {head_dim}. "
                "Reduce --heads or omit --flex"
            )
        device = torch.device(device)
        if device.type not in ("cuda", "xpu"):
            raise ValueError(
                "FlexAttention training requires CUDA or XPU; its CPU/MPS backward "
                f"kernel is unavailable (got {device.type}). Omit --flex"
            )
        from torch.nn.attention.flex_attention import create_block_mask

        length = self.attention_mask.shape[-1]
        levels = torch.cat((
            torch.full((self.cfg.prefix_len,), -1, dtype=torch.long),
            self.level_ids.cpu(),
        )).to(device)

        def mask_mod(b, h, q, kv):
            q = q.clamp(max=length - 1)
            kv = kv.clamp(max=length - 1)
            q_prompt = q < self.cfg.prefix_len
            k_prompt = kv < self.cfg.prefix_len
            same_level = (levels[q] == levels[kv]) & (levels[kv] >= 0)
            return torch.where(q_prompt, k_prompt, k_prompt | same_level)

        self.flex_block_mask = create_block_mask(
            mask_mod, B=None, H=None, Q_LEN=length, KV_LEN=length,
            device=device, BLOCK_SIZE=block_size,
        )
        self.use_flex = True

    def train(self, mode=True):
        super().train(mode)
        self.tokenizer.eval()
        return self

    def null_prompt(self, prompt):
        null = torch.full_like(prompt, self.cfg.pad_token)
        null[:, 0] = self.cfg.bos_token
        return null

    def _prompt_data(self, prompt, valid=None, has_padding=None):
        if prompt.ndim != 2 or prompt.shape[1] != self.cfg.prefix_len:
            raise ValueError(f"prompt must have shape (batch, {self.cfg.prefix_len})")
        if valid is None:
            cached = self._prompt_cache if not is_compiling() else None
            if cached is not None and cached[0] is prompt and cached[1] == prompt._version:
                valid, actual_padding = cached[2], cached[3]
            else:
                valid = prompt != self.cfg.pad_token
                # One host read decides both validation and the masking path.
                all_valid = bool(valid.all())
                if not all_valid and not bool(valid.any(dim=1).all()):
                    raise ValueError("each prompt needs at least one non-padding token")
                actual_padding = not all_valid
                if not is_compiling():
                    # Repeated level evaluations (uncached generation, packed
                    # forwards) reuse the same prompt tensor; keep the
                    # host-read validity result instead of synchronizing once
                    # per pass.
                    self._prompt_cache = (
                        prompt, prompt._version, valid, actual_padding,
                    )
            if has_padding is None:
                has_padding = actual_padding
        elif has_padding is None:
            has_padding = not bool(valid.all())
        positions = torch.arange(self.cfg.prefix_len, device=prompt.device).expand_as(prompt)
        return self.prompt_tokens(prompt), positions, valid, has_padding

    def _level_input(self, cumulative, level: int, batch_size: int):
        if level == 0:
            x = self.queries.expand(batch_size, -1, -1)
        else:
            x = resize(cumulative, self.cfg.levels[level])
        x = self.input_refiners[level](x)
        return self.latent_proj(x) + self.level_embedding.weight[level]

    def _perturb_prefix(self, cumulative):
        """Make training prefixes resemble the generator's own free-running errors."""
        if not self.training:
            return cumulative
        if self.cfg.prefix_dropout > 0:
            drop = torch.rand(
                cumulative.shape[0], 1, 1, device=cumulative.device,
            ) < self.cfg.prefix_dropout
            cumulative = cumulative.masked_fill(drop, 0.0)
        if self.cfg.prefix_noise > 0:
            cumulative = cumulative + torch.randn_like(cumulative) * self.cfg.prefix_noise
        return cumulative

    def _target_layout(self, prompt_length):
        chunks, positions = [], []
        for level, length in enumerate(self.cfg.levels):
            chunks.append((prompt_length, prompt_length + length))
            positions.append(torch.arange(length, device=self.queries.device))
            prompt_length += length
        return chunks, positions

    def _layout(self, active, device, build_mask=True):
        """Chunks, RoPE positions and block-diagonal mask for a level subset."""
        if len(active) == self.cfg.n_levels:
            mask = self.attention_mask if build_mask else None
            return self.level_chunks, self.sequence_positions, mask
        prompt_len = self.cfg.prefix_len
        positions = [torch.arange(prompt_len, device=device)]
        chunks = []
        cursor = prompt_len
        for level in active:
            length = self.cfg.levels[level]
            chunks.append((cursor, cursor + length))
            positions.append(torch.arange(length, device=device))
            cursor += length
        mask = None
        if build_mask:
            mask = torch.zeros(1, 1, cursor, cursor, dtype=torch.bool, device=device)
            mask[:, :, :prompt_len, :prompt_len] = True
            for start, end in chunks:
                mask[:, :, start:end, :prompt_len] = True
                mask[:, :, start:end, start:end] = True
        return tuple(chunks), torch.cat(positions), mask

    def _attention_segments(self, chunks, prompt_valid, has_padding):
        """Independent attention blocks for the prompt and each active level."""
        prompt_mask = None
        if has_padding:
            prompt_mask = prompt_valid[:, None, None, :]
        segments = [(self.cfg.prefix_len, prompt_mask)]
        for start, end in chunks:
            length = end - start
            mask = None if prompt_mask is None else F.pad(
                prompt_mask, (0, length), value=True,
            )
            segments.append((length, mask))
        return segments

    def forward(self, prompt, codes, has_padding=None, perturb=True, levels=None,
                prompt_valid=None):
        if len(codes) != self.cfg.n_levels:
            raise ValueError("expected one target code tensor per level")
        active = self._active_levels(levels)
        subset = len(active) < self.cfg.n_levels
        prompt_x, _, prompt_valid, prompt_padding = self._prompt_data(
            prompt, prompt_valid, has_padding,
        )
        if has_padding is None:
            has_padding = prompt_padding
        B = prompt.shape[0]
        highest = active[-1]
        with torch.no_grad():
            partials = (
                self.tokenizer.quantizer.reconstruct_prefixes(codes[:highest])
                if highest > 0 else None
            )
        inputs = []
        for level in active:
            if level == 0:
                cumulative = torch.zeros(
                    B, self.cfg.ctx_len, self.cfg.latent_dim,
                    device=prompt.device, dtype=self.queries.dtype,
                )
            else:
                cumulative = partials[:, level - 1]
            if perturb:
                cumulative = self._perturb_prefix(cumulative)
            inputs.append(self._level_input(cumulative, level, B))
        x = torch.cat((prompt_x, *inputs), dim=1)
        P = prompt.shape[1]
        use_flex = self.use_flex and not subset
        chunks, sequence_positions, attention_mask = self._layout(
            active, prompt.device, build_mask=use_flex,
        )
        positions = sequence_positions.expand(B, -1)
        score_mod = None
        segments = None
        if use_flex:
            if has_padding:
                key_valid = F.pad(prompt_valid, (0, x.shape[1] - P), value=True)
                mask = attention_mask & key_valid[:, None, None, :]
            else:
                mask = attention_mask
            if has_padding:
                def mask_padded_prompt(score, batch, head, q, kv):
                    prompt_key = kv.clamp(max=P - 1)
                    valid = (kv >= P) | prompt_valid[batch, prompt_key]
                    return torch.where(valid, score, float("-inf"))

                score_mod = mask_padded_prompt
        else:
            mask = None
            segments = self._attention_segments(chunks, prompt_valid, has_padding)
        tables = self.blocks[0].rope.tables(positions) if self.blocks else None
        for block in self.blocks:
            x = block(
                x, positions, mask,
                block_mask=self.flex_block_mask if use_flex else None,
                score_mod=score_mod,
                rope_tables=tables,
                segments=segments,
            )
        x = self.norm(x)
        return [
            self.heads[level](
                x[:, start:end], self.tokenizer.quantizer.embeddings[level].weight,
                self.codebook_entries_sq[level], self.codebook_scales[level],
            )
            for level, (start, end) in zip(active, chunks)
        ]

    def _active_levels(self, levels):
        """Normalize a level subset to sorted, unique, in-range indices."""
        if levels is None:
            return list(range(self.cfg.n_levels))
        active = sorted({int(level) for level in levels})
        if not active:
            raise ValueError("active_levels must name at least one level")
        if active[0] < 0 or active[-1] >= self.cfg.n_levels:
            raise ValueError(
                f"active levels must be in [0, {self.cfg.n_levels - 1}]; "
                f"got {active}"
            )
        return active

    def forward_levels(self, prompt, codes, levels=None, has_padding=None,
                       perturb=True, prompt_valid=None):
        """Return logits for a subset of levels packed into one forward pass.

        Levels are independent under the block-diagonal hierarchy mask, so a
        subset is exactly the same computation as the full forward restricted
        to those levels.
        """
        return self.forward(
            prompt, codes, has_padding=has_padding, perturb=perturb, levels=levels,
            prompt_valid=prompt_valid,
        )

    def corrupt_codes(self, codes):
        flat = torch.cat(codes, dim=1)
        B = flat.shape[0]
        rate = 2.0 * self.cfg.corruption * self.corruption_fractions * torch.rand(
            B, 1, device=flat.device,
        )
        replace = torch.rand(flat.shape, device=flat.device) < rate
        random_codes = torch.randint_like(flat, self.cfg.codebook_size)
        corrupted = torch.where(replace, random_codes, flat)
        return list(corrupted.split(self.cfg.levels, dim=1))

    def _latent_from_logits(self, logits):
        """Differentiable hard-code latent: forward uses argmax, gradients use the softmax."""
        cumulative = None
        for level, score in enumerate(logits):
            probs = score.float().softmax(-1)
            hard = F.one_hot(
                probs.argmax(-1), self.cfg.codebook_size,
            ).to(probs.dtype)
            soft = hard + probs - probs.detach()
            quantized = soft @ self.tokenizer.quantizer.embeddings[level].weight
            contribution = self.tokenizer.quantizer._contribution(
                None, level, quantized=quantized,
            )
            cumulative = contribution if cumulative is None else cumulative + contribution
        return cumulative

    def _byte_loss(self, logits, target, valid):
        latent = self._latent_from_logits(logits)
        byte_logits = self.tokenizer.decode_latent(latent, valid)
        return masked_ce(byte_logits, target, valid, self.cfg.pad_token)

    def _free_byte_loss(self, prompt, target, valid, prompt_valid=None,
                        has_padding=None):
        """Byte loss for the codes the model chooses under its own free-running prefix."""
        with torch.no_grad():
            cache = self.encode_prompt(prompt, prompt_valid, has_padding)
            cumulative = torch.zeros(
                prompt.shape[0], self.cfg.ctx_len, self.cfg.latent_dim,
                device=prompt.device, dtype=self.queries.dtype,
            )
            predicted = []
            for level in range(self.cfg.n_levels):
                logits = self.forward_level(prompt, level, cumulative, cache)
                code = logits.argmax(-1)
                predicted.append(code)
                cumulative = self.tokenizer.quantizer.add_level(cumulative, code, level)
        student = self.forward(
            prompt, predicted, perturb=False, prompt_valid=prompt_valid,
            has_padding=has_padding,
        )
        return self._byte_loss(student, target, valid)

    def loss(self, prompt, codes, target=None, active_levels=None, has_padding=None):
        B = prompt.shape[0]
        if len(codes) != self.cfg.n_levels:
            raise ValueError("expected one target code tensor per level")
        active = self._active_levels(active_levels)
        subset = len(active) < self.cfg.n_levels
        byte_auxiliary = self.cfg.byte_weight > 0 or self.cfg.free_byte_weight > 0
        if byte_auxiliary and target is None:
            raise ValueError("byte_weight and free_byte_weight require target bytes")
        if byte_auxiliary and subset:
            raise ValueError(
                "byte_weight and free_byte_weight need every level; "
                "disable level sampling for byte-auxiliary training"
            )
        dropped = False
        if self.training and self.cfg.prompt_dropout > 0:
            drop = torch.rand(B, device=prompt.device) < self.cfg.prompt_dropout
            prompt = torch.where(drop[:, None], self.null_prompt(prompt), prompt)
            dropped = True
        prompt_valid = prompt != self.cfg.pad_token
        if has_padding is None:
            has_padding = not bool(prompt_valid.all())
            if has_padding and not bool(prompt_valid.any(dim=1).all()):
                raise ValueError("each prompt needs at least one non-padding token")
        elif dropped:
            # A dropped row is the null prompt (BOS + padding), so masks are
            # required; the caller already checked the original prompt rows.
            has_padding = True
        elif has_padding:
            if not bool(prompt_valid.any(dim=1).all()):
                raise ValueError("each prompt needs at least one non-padding token")
        conditioning = self.corrupt_codes(codes) if self.training else [c.clone() for c in codes]
        self_step = self.training and self.cfg.self_condition > 0 and bool(torch.rand(()) < self.cfg.self_condition)
        consistency = prompt.new_zeros((), dtype=self.queries.dtype)
        if self_step:
            with torch.no_grad():
                # A sampled student's prefix may include levels outside the
                # sampled set, and the full objective mixes predictions into
                # every level.  Compute the teacher over the whole hierarchy so
                # the conditioning distribution is the same; the student pass
                # is still restricted to the sampled levels.
                teacher = self.forward(
                    prompt, codes, has_padding=has_padding, prompt_valid=prompt_valid,
                )
                predicted = {
                    level: logit.argmax(-1)
                    for level, logit in enumerate(teacher)
                }
            student_conditioning = list(conditioning)
            for level in range(self.cfg.n_levels):
                # One decision per row and level, broadcast over codes: this is
                # the reference self-conditioning mix, not a per-position mix.
                use_predicted = torch.rand(B, 1, device=prompt.device) < 0.5
                student_conditioning[level] = torch.where(
                    use_predicted, predicted[level], conditioning[level],
                )
            logits = self.forward_levels(
                prompt, student_conditioning, active, has_padding=has_padding,
                prompt_valid=prompt_valid,
            ) if subset else self.forward(
                prompt, student_conditioning, has_padding=has_padding,
                prompt_valid=prompt_valid,
            )
            consistency = torch.stack([
                F.kl_div(
                    F.log_softmax(student.float(), dim=-1),
                    F.log_softmax(teacher[level].float(), dim=-1),
                    log_target=True, reduction="batchmean",
                ) / student.shape[1]
                for level, student in zip(active, logits)
            ]).mean()
        else:
            logits = self.forward_levels(
                prompt, conditioning, active, has_padding=has_padding,
                prompt_valid=prompt_valid,
            ) if subset else self.forward(
                prompt, conditioning, has_padding=has_padding,
                prompt_valid=prompt_valid,
            )

        level_losses = torch.stack([
            F.cross_entropy(
                logit.float().reshape(-1, logit.shape[-1]),
                codes[level].reshape(-1),
            )
            for level, logit in zip(active, logits)
        ])
        weights = self.level_weights.to(level_losses.dtype)
        if subset:
            # Uniformly sampled levels, K/m scaling: E[code_loss] is the full
            # weighted level sum, so sampling does not change the objective.
            code_loss = (self.cfg.n_levels / len(active)) * (
                weights[active] * level_losses
            ).sum()
        else:
            code_loss = (weights * level_losses).sum()
        total = code_loss + self.cfg.consistency_weight * consistency
        with torch.no_grad():
            correct_sum = sum(
                (logit.argmax(-1) == codes[level]).sum()
                for level, logit in zip(active, logits)
            )
            positions = sum(codes[level].numel() for level in active)
            correct = correct_sum.float() / max(positions, 1)
        result = {
            "total": total, "code": code_loss, "consistency": consistency,
            "acc": correct,
            "self": total.detach().new_full((), float(self_step)),
        }
        if byte_auxiliary:
            target = target.long()
            valid = target != self.cfg.pad_token
            if self.cfg.byte_weight > 0:
                byte_loss = self._byte_loss(logits, target, valid)
                total = total + self.cfg.byte_weight * byte_loss
                result["byte"] = byte_loss.detach()
            if self.cfg.free_byte_weight > 0:
                free_byte = self._free_byte_loss(
                    prompt, target, valid, prompt_valid, has_padding,
                )
                total = total + self.cfg.free_byte_weight * free_byte
                result["free_byte"] = free_byte.detach()
            result["total"] = total
        result.update({f"l{level}": value for level, value in zip(active, level_losses)})
        return result

    def encode_prompt(self, prompt, prompt_valid=None, has_padding=None):
        x, positions, valid, prompt_padding = self._prompt_data(
            prompt, prompt_valid, has_padding,
        )
        if has_padding is None:
            has_padding = prompt_padding
        mask = valid[:, None, None, :] if has_padding else None
        tables = self.blocks[0].rope.tables(positions) if self.blocks else None
        cache = []
        for block in self.blocks:
            x, kv = block(x, positions, mask, return_kv=True, rope_tables=tables)
            cache.append(kv)
        return cache, mask

    def forward_level(self, prompt, level: int, cumulative, prefix_cache=None):
        B = prompt.shape[0]
        x = self._level_input(cumulative, level, B)
        length = x.shape[1]
        positions = torch.arange(length, device=x.device).expand(B, length)
        if prefix_cache is not None:
            prompt_mask = prefix_cache[1]
            cache = prefix_cache[0]
            if prompt_mask is None:
                mask = None
            else:
                mask = F.pad(prompt_mask, (0, length), value=True)
            tables = self.blocks[0].rope.tables(positions) if self.blocks else None
            for i, block in enumerate(self.blocks):
                x = block(
                    x, positions, mask, past_kv=cache[i], rope_tables=tables,
                )
        else:
            prompt_x, prompt_pos, pvalid, has_padding = self._prompt_data(prompt)
            prompt_len = prompt.shape[1]
            positions = torch.cat((prompt_pos, positions), dim=1)
            x = torch.cat((prompt_x, x), dim=1)
            prompt_mask = pvalid[:, None, None, :] if has_padding else None
            level_mask = None if prompt_mask is None else F.pad(
                prompt_mask, (0, length), value=True,
            )
            segments = [(prompt_len, prompt_mask), (length, level_mask)]
            tables = self.blocks[0].rope.tables(positions) if self.blocks else None
            for block in self.blocks:
                x = block(
                    x, positions, None, rope_tables=tables, segments=segments,
                )
            x = x[:, prompt_len:]
        return self.heads[level](
            self.norm(x), self.tokenizer.quantizer.embeddings[level].weight,
            self.codebook_entries_sq[level], self.codebook_scales[level],
        )

    @torch.no_grad()
    def generate(self, prompt, temperature=1.0, top_k=0, top_p=1.0,
                 guidance=0.0, use_cache=True, early_exit=0.0,
                 refine_steps=0, refine_threshold=0.8, guidance_ramp=True):
        if not math.isfinite(guidance) or guidance < 0:
            raise ValueError("guidance must be finite and non-negative")
        if not math.isfinite(early_exit) or not 0.0 <= early_exit <= 1.0:
            raise ValueError("early_exit must be in [0, 1]")
        if refine_steps < 0:
            raise ValueError("refine_steps must be non-negative")
        if not math.isfinite(refine_threshold) or refine_threshold < 0.0:
            raise ValueError("refine_threshold must be finite and non-negative")
        started = time.time()
        original_batch = prompt.shape[0]
        if guidance > 0:
            prompt = torch.cat((prompt, self.null_prompt(prompt)), dim=0)
        B = prompt.shape[0]
        cache = self.encode_prompt(prompt) if use_cache else None
        cumulative = torch.zeros(
            B, self.cfg.ctx_len, self.cfg.latent_dim,
            device=prompt.device, dtype=self.queries.dtype,
        )
        generated = []
        levels_used = self.cfg.n_levels
        decoder_nfe = 0
        for level in range(self.cfg.n_levels):
            logits = self.forward_level(prompt, level, cumulative, cache)
            if guidance > 0:
                scale = guidance * level / max(self.cfg.n_levels - 1, 1) if guidance_ramp else guidance
                logits = (1.0 + scale) * logits[:original_batch] - scale * logits[original_batch:]
            codes = sample_logits(logits, temperature, top_k, top_p)
            if guidance > 0:
                codes = torch.cat((codes, codes), dim=0)
            generated.append(codes)
            cumulative = self.tokenizer.quantizer.add_level(cumulative, codes, level)
            enough_levels = level + 1 >= max(2, self.cfg.n_levels // 2)
            if early_exit > 0 and enough_levels and level + 1 < self.cfg.n_levels:
                valid = torch.ones(B, self.cfg.ctx_len, dtype=torch.bool, device=prompt.device)
                partial_logits = self.tokenizer.decode_latent(cumulative, valid, mask=None)
                confidence = partial_logits[..., :256].float().softmax(-1).max(-1).values
                confidence = confidence.mean(-1).min()
                decoder_nfe += 1
                if confidence >= early_exit:
                    levels_used = level + 1
                    break
        codes = [code[:original_batch] for code in generated]
        tokens, decode_stats = self.tokenizer.decode(
            codes, refine_steps=refine_steps, refine_threshold=refine_threshold,
        )
        branches = 2 if guidance > 0 else 1
        level_nfe = levels_used * branches
        prompt_nfe = branches if use_cache else 0
        return tokens, {
            "codes": codes,
            "levels_used": levels_used,
            "level_nfe": level_nfe,
            "prompt_nfe": prompt_nfe,
            "generator_nfe": level_nfe + prompt_nfe,
            "decoder_nfe": decoder_nfe + 1,
            "confidence": decode_stats["confidence"],
            "refiner_nfe": decode_stats["refiner_nfe"],
            "elapsed": time.time() - started,
        }
