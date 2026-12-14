"""Export: GGUF, safetensors and exact LLaMA-conversion parity."""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

from mariana.config import Config
from mariana.model import MarianaLM
from mariana.train import corrupt_batch, hybrid_losses


def tiny_cfg() -> Config:
    return Config(
        ctx_len=32, dim=64, n_heads=4, n_pre=1, n_core=1, n_post=1,
        max_loops=2, block_size=16, mlp_mult=2,
    )


def test_export_gguf_and_safetensors():
    from mariana.export.gguf_export import export_gguf
    from mariana.export.safetensors import export_safetensors

    cfg = tiny_cfg()
    model = MarianaLM(cfg)
    sd = model.state_dict()
    with tempfile.TemporaryDirectory() as d:
        gguf_path = export_gguf(sd, cfg, os.path.join(d, "m.gguf"), dtype="f32")
        assert os.path.getsize(gguf_path) > 1000
        with open(gguf_path, "rb") as f:
            assert f.read(4) == b"GGUF"
        assert os.path.exists(os.path.join(d, "Modelfile"))

        st_path = export_safetensors(sd, cfg, os.path.join(d, "m.safetensors"))
        from safetensors import safe_open

        with safe_open(st_path, framework="pt") as f:
            keys = list(f.keys())
        assert any(k.startswith("blk.") for k in keys)
        assert "token_embd.weight" in keys
        n_layers = cfg.n_pre + cfg.n_core * cfg.max_loops + cfg.n_post
        assert f"blk.{n_layers - 1}.attn_q.weight" in keys


def test_llama_export_rejects_cf_loopt():
    """GGUF/LLaMA conversion cannot represent the cross-frequency loop state."""
    from mariana.export.compat import to_llama_state

    cfg = tiny_cfg()
    cfg.cf_loopt = True
    model = MarianaLM(cfg)
    with pytest.raises(ValueError, match="CF-LoopT"):
        to_llama_state(model.state_dict(), cfg)


def test_llama_export_rejects_quiet_attention():
    """llama.cpp runs plain softmax, so a softmax1 graph is not convertible."""
    from mariana.export.compat import to_llama_state

    cfg = tiny_cfg()
    cfg.quiet_attention = True
    model = MarianaLM(cfg)
    with pytest.raises(ValueError, match="QuietAttention"):
        to_llama_state(model.state_dict(), cfg)


def test_quiet_attention_onnx_export_is_exact(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from mariana.export.onnx_export import ARWrapper, export_onnx

    cfg = tiny_cfg()
    cfg.quiet_attention = True
    model = MarianaLM(cfg).eval()
    out = export_onnx(model, cfg, str(tmp_path / "quiet.onnx"), verify=False)
    assert os.path.getsize(out) > 1000

    wrapper = ARWrapper(model)
    x = torch.randint(0, 256, (1, 16), dtype=torch.long)
    session = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    got = session.run(["logits"], {"tokens": x.numpy()})[0]
    with torch.no_grad():
        reference = wrapper(x).numpy()
    assert abs(reference - got).max() < 1e-2


def test_quiet_attention_raw_safetensors_records_the_flag(tmp_path):
    """Raw weights stay lossless and the config must carry the architecture."""
    from mariana.export.safetensors import export_safetensors

    cfg = tiny_cfg()
    cfg.quiet_attention = True
    model = MarianaLM(cfg).eval()
    export_safetensors(
        model.state_dict(), cfg, str(tmp_path / "quiet.safetensors"),
        llama_compat=False,
    )
    config = (tmp_path / "quiet.config.json").read_text()
    assert '"quiet_attention": true' in config


def test_cf_loopt_onnx_export_keeps_the_loop_state(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from mariana.export.onnx_export import export_onnx

    cfg = tiny_cfg()
    cfg.cf_loopt = True
    model = MarianaLM(cfg).eval()
    with torch.no_grad():
        model.cf_loopt.loop_embed.normal_(0.0, 0.02)
        model.cf_loopt.gate.fill_(0.05)
    out = export_onnx(model, cfg, str(tmp_path / "cf.onnx"), verify=True)
    assert os.path.getsize(out) > 1000


def test_moe_and_cf_onnx_and_raw_safetensors_export(tmp_path):
    """MoE and CF-LoopT share the full-graph ONNX and raw-weight export paths."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from safetensors import safe_open

    from mariana.export.onnx_export import export_onnx
    from mariana.export.safetensors import export_safetensors

    cfg = tiny_cfg()
    cfg.use_moe = True
    cfg.moe_experts = 2
    cfg.moe_topk = 1
    cfg.cf_loopt = True
    model = MarianaLM(cfg).eval()

    onnx_path = export_onnx(model, cfg, str(tmp_path / "moe-cf.onnx"), verify=True)
    assert os.path.getsize(onnx_path) > 1000

    raw_path = export_safetensors(
        model.state_dict(), cfg, str(tmp_path / "moe-cf.safetensors"),
        llama_compat=False,
    )
    with safe_open(raw_path, framework="pt") as f:
        keys = set(f.keys())
    assert any(".mlp.router." in key for key in keys)
    assert any(key.startswith("cf_loopt.") for key in keys)
    assert os.path.exists(str(tmp_path / "moe-cf.config.json"))


def test_export_validates_cf_before_the_optional_writer(monkeypatch):
    from mariana.export import gguf_export, safetensors

    cfg = tiny_cfg()
    cfg.cf_loopt = True
    state = MarianaLM(cfg).state_dict()

    def missing_writer():
        raise SystemExit("optional writer is missing")

    monkeypatch.setattr(gguf_export, "_require_gguf", missing_writer)
    with pytest.raises(ValueError, match="CF-LoopT"):
        gguf_export.export_gguf(state, cfg, "unused.gguf")

    monkeypatch.setattr(safetensors, "_require_safetensors", missing_writer)
    with pytest.raises(ValueError, match="CF-LoopT"):
        safetensors.export_safetensors(state, cfg, "unused.safetensors")


def test_llama_compat_parity():
    """Converted LLaMA-format weights must reproduce the AR forward exactly."""
    from mariana.export.compat import to_llama_state

    cfg = tiny_cfg()
    model = MarianaLM(cfg)

    # Train briefly so the adaLN bias is nonzero.  The export identity must
    # hold after training, not only at initialization.
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    train_x = torch.randint(0, 256, (4, cfg.ctx_len + 1))
    train_mask = torch.tril(torch.ones(cfg.ctx_len, cfg.ctx_len)).bool().unsqueeze(0).unsqueeze(0)
    for _ in range(5):
        inputs, targets, originals, times, region, attn_mask, _ = corrupt_batch(train_x, cfg)
        losses = hybrid_losses(model, inputs, targets, originals, times, region, attn_mask,
                               None, cfg, train_mask, cfg.max_loops)
        opt.zero_grad()
        losses["total"].backward()
        opt.step()
    # Simulate a checkpoint with a nonzero adaLN bias.  The export identity
    # must hold when the bias is present, because the block subtracts it.
    with torch.no_grad():
        for blk in list(model.pre) + list(model.core) + list(model.post):
            if blk.adaln.bias is not None:
                blk.adaln.bias.normal_(0.0, 0.05)
    model.eval()

    sd = model.state_dict()
    llama_sd = to_llama_state(sd, cfg)

    T = 16
    x = torch.randint(0, 256, (1, T))
    zeros = torch.zeros(1, T, dtype=torch.long)
    causal = torch.tril(torch.ones(T, T)).bool().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        ref, _, _ = model(x, zeros, zeros, causal)

    # manual LLaMA-architecture forward using the converted weights
    import torch.nn.functional as F

    def rms(h, w, eps=1e-6):
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w

    h = llama_sd["token_embd.weight"][x]
    half = cfg.head_dim // 2
    pos = torch.arange(T, dtype=torch.float32)
    freqs = 1.0 / (cfg.rope_base_pos ** (torch.arange(half).float() / half))
    ang = torch.outer(pos, freqs)  # (T, half) NeoX layout
    cos, sin = torch.cos(ang)[None, None], torch.sin(ang)[None, None]

    def rope(t):  # (1, nh, T, hd) half-split rotation
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    n_layers = cfg.n_layers
    for l in range(n_layers):
        p = f"blk.{l}."
        r = h
        hn = rms(h, llama_sd[p + "attn_norm.weight"])
        q = (hn @ llama_sd[p + "attn_q.weight"].T).view(1, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        k = (hn @ llama_sd[p + "attn_k.weight"].T).view(1, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        v = (hn @ llama_sd[p + "attn_v.weight"].T).view(1, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        q, k = rope(q), rope(k)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).reshape(1, T, cfg.dim) @ llama_sd[p + "attn_output.weight"].T
        h = r + o
        r = h
        hn = rms(h, llama_sd[p + "ffn_norm.weight"])
        h = r + (F.silu(hn @ llama_sd[p + "ffn_gate.weight"].T)
                 * (hn @ llama_sd[p + "ffn_up.weight"].T)) @ llama_sd[p + "ffn_down.weight"].T
    logits = rms(h, llama_sd["output_norm.weight"]) @ llama_sd["output.weight"].T
    torch.testing.assert_close(logits, ref, atol=1e-3, rtol=1e-3)
