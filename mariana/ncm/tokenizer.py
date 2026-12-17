from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NCMConfig
from .layers import Block, RMSNorm
from .quantizer import ResidualQuantizer


_NO_MASK = object()


def _padding_mask(valid):
    return None if bool(valid.all()) else valid[:, None, None, :]


def masked_ce(logits, targets, mask=None, ignore_index=257):
    losses = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
        ignore_index=ignore_index, reduction="none",
    ).view_as(targets)
    if mask is None:
        mask = targets != ignore_index
    return (losses * mask).sum() / mask.sum().clamp_min(1)


class ByteRefiner(nn.Module):
    def __init__(self, cfg: NCMConfig):
        super().__init__()
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab_size, cfg.latent_dim)
        self.latent = nn.Linear(cfg.latent_dim, cfg.latent_dim, bias=False)
        self.blocks = nn.ModuleList([
            Block(cfg.latent_dim, cfg.n_heads, cfg.mlp_mult, cfg.dropout, cfg.rope_base)
            for _ in range(cfg.refiner_layers)
        ])
        self.norm = RMSNorm(cfg.latent_dim)
        self.head = nn.Linear(cfg.latent_dim, cfg.vocab_size, bias=False)
        self.head.weight = self.tokens.weight

    def forward(self, tokens, latent, valid, mask=_NO_MASK):
        if mask is _NO_MASK:
            mask = _padding_mask(valid)
        x = self.tokens(tokens) + self.latent(latent)
        positions = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
        tables = self.blocks[0].rope.tables(positions) if self.blocks else None
        for block in self.blocks:
            x = block(x, positions, mask, rope_tables=tables)
        return self.head(self.norm(x))


class MultiscaleTokenizer(nn.Module):
    def __init__(self, cfg: NCMConfig):
        super().__init__()
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab_size, cfg.latent_dim)
        self.encoder = nn.ModuleList([
            Block(cfg.latent_dim, cfg.n_heads, cfg.mlp_mult, cfg.dropout, cfg.rope_base)
            for _ in range(cfg.encoder_layers)
        ])
        self.decoder = nn.ModuleList([
            Block(cfg.latent_dim, cfg.n_heads, cfg.mlp_mult, cfg.dropout, cfg.rope_base)
            for _ in range(cfg.decoder_layers)
        ])
        self.enc_norm = RMSNorm(cfg.latent_dim)
        self.dec_norm = RMSNorm(cfg.latent_dim)
        self.quantizer = ResidualQuantizer(
            cfg.latent_dim, cfg.levels, cfg.codebook_size,
            cfg.commitment, cfg.ema_decay, cfg.dead_threshold, cfg.all_level_vq,
        )
        self.output = nn.Linear(cfg.latent_dim, cfg.vocab_size, bias=False)
        self.output.weight = self.tokens.weight
        self.refiner = ByteRefiner(cfg) if cfg.refiner_layers > 0 else None
        fractions = torch.tensor([
            1.0 - 0.5 * level / max(cfg.n_levels - 1, 1)
            for level in range(cfg.n_levels)
        ])
        self.register_buffer(
            "corruption_fractions",
            torch.repeat_interleave(fractions, torch.tensor(cfg.levels)),
            persistent=False,
        )

    def _positions(self, tokens):
        return torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)

    def _encode_tokens(self, tokens, mask):
        x = self.tokens(tokens)
        positions = self._positions(tokens)
        tables = self.encoder[0].rope.tables(positions) if self.encoder else None
        for block in self.encoder:
            x = block(x, positions, mask, rope_tables=tables)
        return x

    def _valid_mask(self, valid, has_padding):
        if has_padding is None:
            return _padding_mask(valid)
        return valid[:, None, None, :] if has_padding else None

    def encode_z(self, tokens, has_padding=None):
        if tokens.shape[1] != self.cfg.ctx_len:
            raise ValueError(f"expected sequences of length {self.cfg.ctx_len}")
        valid = tokens != self.cfg.pad_token
        mask = self._valid_mask(valid, has_padding)
        x = self._encode_tokens(tokens, mask)
        return F.rms_norm(self.enc_norm(x), (self.cfg.latent_dim,)), valid

    def decode_latent(self, latent, valid, mask=_NO_MASK):
        if mask is _NO_MASK:
            mask = _padding_mask(valid)
        positions = torch.arange(latent.shape[1], device=latent.device).expand(latent.shape[:2])
        tables = self.decoder[0].rope.tables(positions) if self.decoder else None
        for block in self.decoder:
            latent = block(latent, positions, mask, rope_tables=tables)
        return self.output(self.dec_norm(latent))

    def _greedy_bytes(self, logits, valid):
        tokens = logits[..., :256].argmax(-1)
        return torch.where(valid, tokens, self.cfg.pad_token)

    def forward(self, tokens, has_padding=None):
        if tokens.shape[1] != self.cfg.ctx_len:
            raise ValueError(f"expected sequences of length {self.cfg.ctx_len}")
        valid = tokens != self.cfg.pad_token
        mask = self._valid_mask(valid, has_padding)
        x = self._encode_tokens(tokens, mask)
        z = F.rms_norm(self.enc_norm(x), (self.cfg.latent_dim,))
        selected, full, codes, vq, qmetrics, truncated = self.quantizer(
            z, self.cfg.nested_dropout
        )
        nested_recon = (
            self.training and self.cfg.full_recon_weight < 1.0
            and self.cfg.nested_dropout > 0
        )
        truncated_rows = None
        selected_logits = None
        if nested_recon:
            batch = tokens.shape[0]
            # One host-read index list replaces repeated boolean indexing
            # (each boolean mask triggers its own nonzero synchronization).
            truncated_rows = truncated.nonzero(as_tuple=True)[0]
            if truncated_rows.numel():
                # Only rows with a cutoff below the final level differ from the
                # full latent.  Decoding the rest twice was pure duplicate work;
                # their selected loss is exactly their full loss.
                valid_rows = valid.index_select(0, truncated_rows)
                paired_mask = None if mask is None else torch.cat(
                    (mask, valid_rows[:, None, None, :]), dim=0,
                )
                paired_logits = self.decode_latent(
                    torch.cat((full, selected.index_select(0, truncated_rows)), dim=0),
                    torch.cat((valid, valid_rows), dim=0),
                    mask=paired_mask,
                )
                full_logits, selected_logits = paired_logits.split(batch, dim=0)
            else:
                full_logits = self.decode_latent(full, valid, mask=mask)
        else:
            full_logits = self.decode_latent(full, valid, mask=mask)
        if selected_logits is not None:
            vocab = full_logits.shape[-1]
            valid_rows = valid.index_select(0, truncated_rows)
            tokens_rows = tokens.index_select(0, truncated_rows)
            full_positions = F.cross_entropy(
                full_logits.float().reshape(-1, vocab), tokens.reshape(-1),
                ignore_index=self.cfg.pad_token, reduction="none",
            ).view_as(tokens)
            full_loss = (full_positions * valid).sum() / valid.sum().clamp_min(1)
            selected_positions = F.cross_entropy(
                selected_logits.float().reshape(-1, vocab),
                tokens_rows.reshape(-1),
                ignore_index=self.cfg.pad_token, reduction="none",
            ).view_as(tokens_rows)
            selected_total = (full_positions * valid).sum() - (
                full_positions.index_select(0, truncated_rows) * valid_rows
            ).sum() + (selected_positions * valid_rows).sum()
            selected_loss = selected_total / valid.sum().clamp_min(1)
        else:
            full_loss = masked_ce(full_logits, tokens, valid, self.cfg.pad_token)
            selected_loss = full_loss
        if nested_recon:
            recon = (
                self.cfg.full_recon_weight * full_loss
                + (1.0 - self.cfg.full_recon_weight) * selected_loss
            )
        else:
            recon = full_loss

        with torch.no_grad():
            initial = self._greedy_bytes(full_logits, valid)
            repair_mask = valid & (initial != tokens)
            if self.training:
                repair_mask = repair_mask | (
                    valid & (torch.rand(tokens.shape, device=tokens.device) < 0.1)
                )
            corrupted = initial.masked_fill(repair_mask, self.cfg.mask_token)
        robust = full_loss.new_zeros(())
        if self.training and self.cfg.robust_recon > 0:
            robust = self._robust_reconstruction(tokens, valid, codes, mask)
        # Training always has random repair positions, so skip the host read
        # there; evaluation keeps the skip-empty-repairs fast path.
        if self.refiner is not None and (self.training or bool(repair_mask.any())):
            refined_logits = self.refiner(corrupted, full, valid, mask)
            refine = masked_ce(refined_logits, tokens, repair_mask, self.cfg.pad_token)
            with torch.no_grad():
                refined = self._greedy_bytes(refined_logits, valid)
                refine_acc = (
                    ((refined == tokens) & repair_mask).sum().float()
                    / repair_mask.sum().clamp_min(1)
                )
        else:
            refine = full_loss.new_zeros(())
            refine_acc = full_loss.new_zeros(())
        with torch.no_grad():
            recon_acc = (
                ((initial == tokens) & valid).sum().float()
                / valid.sum().clamp_min(1)
            )
        total = (
            recon + vq + self.cfg.refiner_weight * refine
            + self.cfg.robust_recon * robust
        )
        return {
            "total": total, "recon": recon, "vq": vq, "refine": refine,
            "acc": recon_acc, "repair_acc": refine_acc, "robust": robust, **qmetrics,
        }

    def _robust_reconstruction(self, tokens, valid, codes, mask=_NO_MASK):
        """Decode a latent built from erroneous codes, as generation will.

        The generator conditions finer levels on its own coarse predictions, so
        inference latents contain wrong codes.  Training the frozen decoder on
        random code replacements teaches the cumulative hierarchy to correct
        them; the same level-dependent rates as stage-2 corruption are used.
        """
        flat = torch.cat(codes, dim=1)
        rate = 2.0 * self.cfg.corruption * self.corruption_fractions * torch.rand(
            flat.shape[0], 1, device=flat.device,
        )
        replace = torch.rand(flat.shape, device=flat.device) < rate
        random_codes = torch.randint_like(flat, self.cfg.codebook_size)
        corrupted = torch.where(replace, random_codes, flat).split(self.cfg.levels, dim=1)
        latent = self.quantizer.reconstruct_full(list(corrupted))
        logits = self.decode_latent(latent, valid, mask=mask)
        return masked_ce(logits, tokens, valid, self.cfg.pad_token)

    @torch.no_grad()
    def encode(self, tokens, has_padding=None):
        z, _ = self.encode_z(tokens, has_padding=has_padding)
        return self.quantizer.encode(z)

    @torch.no_grad()
    def decode(self, codes, upto: int | None = None, valid=None,
               refine_steps: int = 0, refine_threshold: float = 0.8):
        latent = self.quantizer.reconstruct(codes, upto)
        if valid is None:
            valid = torch.ones(
                codes[0].shape[0], self.cfg.ctx_len,
                dtype=torch.bool, device=latent.device,
            )
            mask = None
        else:
            mask = _padding_mask(valid)
        logits = self.decode_latent(latent, valid, mask=mask)
        tokens = self._greedy_bytes(logits, valid)
        confidence = logits[..., :256].float().softmax(-1).max(-1).values
        repairs = 0
        for _ in range(refine_steps):
            if self.refiner is None:
                break
            low = valid & (confidence < refine_threshold)
            if not low.any():
                break
            corrupted = tokens.masked_fill(low, self.cfg.mask_token)
            refined_logits = self.refiner(corrupted, latent, valid, mask)
            refined = self._greedy_bytes(refined_logits, valid)
            refined_conf = refined_logits[..., :256].float().softmax(-1).max(-1).values
            accepted = low & (refined_conf >= confidence)
            tokens = torch.where(accepted, refined, tokens)
            confidence = torch.where(accepted, refined_conf, confidence)
            repairs += 1
            if not bool(accepted.any()):
                break
        return tokens, {"confidence": confidence, "refiner_nfe": repairs}
