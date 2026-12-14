"""Native LoRA layers: zero start, freezing, merging, storage and PEFT interoperability."""

from __future__ import annotations

import json
import sys
import types

import pytest
import torch
from torch import nn

from mariana.studio.finetune.lora import (
    LoRALinear,
    count_parameters,
    estimate_lora_parameters,
    find_target_modules,
    inject_lora,
    load_adapter,
    merge_adapter,
    save_adapter,
    select_target_names,
)


class Conv1D(nn.Module):
    """A stand-in for the GPT-2 layer of the same name: weight is ``(in, out)``."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.nf = out_features

    def forward(self, x):
        return x @ self.weight + self.bias


PackedParams4bit = type("Params4bit", (nn.Parameter,), {})


class PackedLinear(nn.Linear):
    """A stand-in for bitsandbytes' packed 4-bit storage with logical module dimensions."""

    def __init__(self, in_features: int = 16, out_features: int = 8):
        super().__init__(in_features, out_features)
        self.weight = PackedParams4bit(
            torch.zeros(in_features * out_features // 2, 1, dtype=torch.uint8),
            requires_grad=False,
        )


class SingleLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.proj = layer

    def forward(self, x):
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x):
        return self.mlp(torch.tanh(self.q_proj(x) + self.v_proj(x)))


class TinyModel(nn.Module):
    def __init__(self, dim: int = 8, vocab: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([Block(dim), Block(dim)])
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, tokens):
        hidden = self.embed(tokens)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.lm_head(hidden)


def _train_a_little(model, tokens):
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
    for _ in range(3):
        optimizer.zero_grad()
        model(tokens).pow(2).mean().backward()
        optimizer.step()


def test_update_starts_at_zero_and_only_lora_weights_train():
    torch.manual_seed(0)
    model = TinyModel()
    tokens = torch.randint(0, 16, (2, 5))
    before = model(tokens).detach().clone()
    frozen = {name: value.detach().clone() for name, value in model.named_parameters()}
    names = inject_lora(model, r=4, alpha=8, dropout=0.0)
    assert names == ["layers.0.q_proj", "layers.0.v_proj", "layers.1.q_proj", "layers.1.v_proj"]
    assert torch.equal(model(tokens), before)
    total, trainable = count_parameters(model)
    assert trainable == 4 * 4 * (8 + 8) and 0 < trainable < total
    _train_a_little(model, tokens)
    assert not torch.allclose(model(tokens), before)
    for name, value in frozen.items():
        current = dict(model.named_parameters()).get(name.replace(".weight", ".base.weight")
                                                   .replace(".bias", ".base.bias"))
        if current is None:
            current = dict(model.named_parameters())[name]
        assert torch.equal(current, value), name


@pytest.mark.parametrize("layer", [nn.Linear(6, 4), Conv1D(6, 4)], ids=["linear", "conv1d"])
def test_merged_layer_reproduces_the_wrapped_forward(layer):
    torch.manual_seed(1)
    wrapped = LoRALinear(layer, r=2, alpha=4, dropout=0.0)
    nn.init.normal_(wrapped.lora_B.weight, std=0.3)
    x = torch.randn(3, 6)
    expected = wrapped(x).detach()
    merged = wrapped.merged()
    assert merged is layer
    assert torch.allclose(merged(x), expected, atol=1e-5)
    assert torch.allclose(wrapped(x), expected, atol=1e-5)  # a merged wrapper adds nothing twice


def _dora_reference(wrapped, layer, x):
    weight = layer.weight.float()
    if wrapped.fan_in_fan_out:
        weight = weight.T
    delta = wrapped.scaling * (
        wrapped.lora_B.weight.float() @ wrapped.lora_A.weight.float()
    )
    norm = torch.linalg.vector_norm(weight + delta, dim=1).clamp_min(1e-12)
    effective = (weight + delta) * (wrapped.magnitude.detach() / norm).unsqueeze(1)
    return x @ effective.T + (layer.bias if layer.bias is not None else 0)


@pytest.mark.parametrize("layer", [nn.Linear(6, 4), Conv1D(6, 4)], ids=["linear", "conv1d"])
def test_dora_starts_as_the_base_and_merges_exactly(layer):
    torch.manual_seed(3)
    wrapped = LoRALinear(layer, r=2, alpha=4, dropout=0.0, use_dora=True)
    x = torch.randn(3, 6)
    base_out = layer(x).detach()
    torch.testing.assert_close(wrapped(x), base_out, atol=1e-6, rtol=1e-6)
    weight = layer.weight.T if wrapped.fan_in_fan_out else layer.weight
    torch.testing.assert_close(
        wrapped.magnitude.detach(), torch.linalg.vector_norm(weight, dim=1),
        atol=1e-6, rtol=1e-6,
    )
    with torch.no_grad():
        nn.init.normal_(wrapped.lora_B.weight, std=0.3)
    expected = _dora_reference(wrapped, layer, x)
    torch.testing.assert_close(wrapped(x), expected, atol=1e-5, rtol=1e-5)
    merged = wrapped.merged()
    torch.testing.assert_close(merged(x), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wrapped(x), expected, atol=1e-5, rtol=1e-5)


def test_dora_injection_trains_magnitudes_and_round_trips(tmp_path):
    torch.manual_seed(4)
    model = TinyModel()
    reference = TinyModel()
    reference.load_state_dict(model.state_dict())
    tokens = torch.randint(0, 16, (2, 5))
    before = model(tokens).detach()
    names = inject_lora(model, r=4, alpha=8, dropout=0.0, use_dora=True)
    assert torch.equal(model(tokens), before)
    total, trainable = count_parameters(model)
    assert trainable == 4 * 4 * (8 + 8) + 4 * 8 and 0 < trainable < total
    _train_a_little(model, tokens)
    tuned = model(tokens).detach()
    save_adapter(model, tmp_path / "adapter", base_model="tiny", r=4, alpha=8, dropout=0.0,
                 target_modules=names, use_dora=True)
    config = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert config["use_dora"] is True
    from safetensors.torch import load_file

    state = load_file(str(tmp_path / "adapter" / "adapter_model.safetensors"))
    assert any(key.endswith(".lora_magnitude_vector.default.weight") for key in state)
    assert load_adapter(reference, tmp_path / "adapter") == names
    torch.testing.assert_close(reference(tokens), tuned, atol=1e-6, rtol=1e-6)
    merge_adapter(reference)
    torch.testing.assert_close(reference(tokens), tuned, atol=1e-5, rtol=1e-5)


def test_dora_accepts_a_bare_peft_magnitude_key(tmp_path):
    torch.manual_seed(5)
    model = TinyModel()
    reference = TinyModel()
    reference.load_state_dict(model.state_dict())
    tokens = torch.randint(0, 16, (2, 5))
    names = inject_lora(model, r=4, alpha=8, dropout=0.0, use_dora=True)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LoRALinear):
                nn.init.normal_(module.lora_B.weight, std=0.2)
    tuned = model(tokens).detach()
    save_adapter(model, tmp_path / "adapter", base_model="tiny", r=4, alpha=8, dropout=0.0,
                 target_modules=names, use_dora=True)
    from safetensors.torch import load_file, save_file

    source = tmp_path / "adapter" / "adapter_model.safetensors"
    state = load_file(str(source))
    legacy = {
        key.replace(".lora_magnitude_vector.default.weight",
                    ".lora_magnitude_vector.weight"): value
        for key, value in state.items()
    }
    save_file(legacy, str(source), metadata={"format": "pt"})
    assert load_adapter(reference, tmp_path / "adapter") == names
    torch.testing.assert_close(reference(tokens), tuned, atol=1e-6, rtol=1e-6)


def test_dora_half_precision_keeps_float32_adapter():
    base = nn.Linear(6, 4).to(torch.bfloat16)
    wrapped = LoRALinear(base, r=2, alpha=4, dropout=0.0, use_dora=True)
    with torch.no_grad():
        nn.init.normal_(wrapped.lora_B.weight, std=0.3)
    output = wrapped(torch.randn(2, 6, dtype=torch.bfloat16))
    assert output.dtype == torch.bfloat16
    assert wrapped.magnitude.dtype == torch.float32
    output.float().sum().backward()
    assert wrapped.magnitude.grad is not None


def test_packed_quantized_weight_uses_the_module_dimensions():
    layer = PackedLinear(16, 8)
    assert tuple(layer.weight.shape) == (64, 1)  # packed bytes, not (8, 16)
    wrapped = LoRALinear(layer, r=2, alpha=4, dropout=0.0)
    assert (wrapped.in_features, wrapped.out_features) == (16, 8)
    assert tuple(wrapped.lora_A.weight.shape) == (2, 16)
    assert tuple(wrapped.lora_B.weight.shape) == (8, 2)
    with pytest.raises(ValueError, match="quantized base cannot be merged"):
        wrapped.merged()


def test_dora_dequantizes_a_packed_weight_through_bitsandbytes(monkeypatch):
    dequantized = torch.randn(8, 16)  # (out, in)
    seen = {}
    functional = types.ModuleType("bitsandbytes.functional")

    def fake_dequantize(data, state):
        seen["data"], seen["state"] = data, state
        return dequantized

    functional.dequantize_4bit = fake_dequantize
    package = types.ModuleType("bitsandbytes")
    package.functional = functional
    monkeypatch.setitem(sys.modules, "bitsandbytes", package)
    monkeypatch.setitem(sys.modules, "bitsandbytes.functional", functional)

    layer = PackedLinear(16, 8)
    state = object()
    layer.weight.quant_state = state
    wrapped = LoRALinear(layer, r=2, alpha=4, dropout=0.0, use_dora=True)
    assert seen["state"] is state
    assert seen["data"].dtype == torch.uint8 and tuple(seen["data"].shape) == (64, 1)
    assert torch.equal(seen["data"], layer.weight.data)
    assert tuple(wrapped.magnitude.shape) == (8,)
    torch.testing.assert_close(wrapped.magnitude, dequantized.norm(dim=1))


def _bnb_4bit_linear(weight: torch.Tensor):
    bnb = pytest.importorskip("bitsandbytes")
    try:
        packed, state = bnb.functional.quantize_4bit(weight, blocksize=64, quant_type="nf4")
        dequantized = bnb.functional.dequantize_4bit(packed, state)
    except Exception as error:  # a platform without the bitsandbytes CPU backend
        pytest.skip(f"bitsandbytes 4-bit quantization is unavailable: {error}")

    class QuantizedLinear(nn.Linear):
        def __init__(self):
            super().__init__(weight.shape[1], weight.shape[0])
            self.weight = bnb.nn.Params4bit(
                packed, requires_grad=False, quant_state=state, bnb_quantized=True)
            self.bias = nn.Parameter(torch.zeros(weight.shape[0]), requires_grad=False)

        def forward(self, x):
            w = bnb.functional.dequantize_4bit(self.weight.data, self.weight.quant_state)
            return x @ w.T + self.bias

    return QuantizedLinear(), dequantized.float()


def _bnb_8bit_linear(weight: torch.Tensor):
    bnb = pytest.importorskip("bitsandbytes")
    try:
        values, scales, _ = bnb.functional.int8_vectorwise_quant(weight)
        dequantized = bnb.functional.int8_vectorwise_dequant(values, scales)
    except Exception as error:  # a platform without the bitsandbytes CPU backend
        pytest.skip(f"bitsandbytes 8-bit quantization is unavailable: {error}")

    class QuantizedLinear(nn.Linear):
        def __init__(self):
            super().__init__(weight.shape[1], weight.shape[0])
            self.weight = bnb.nn.Int8Params(
                values, requires_grad=False, has_fp16_weights=False, CB=values, SCB=scales)
            self.bias = nn.Parameter(torch.zeros(weight.shape[0]), requires_grad=False)
            self.state = None  # no initialized state: the weight scales must be used

        def forward(self, x):
            w = bnb.functional.int8_vectorwise_dequant(self.weight.data, self.weight.SCB)
            return x @ w.T + self.bias

    return QuantizedLinear(), dequantized.float()


def test_dora_reads_a_bitsandbytes_4bit_weight():
    torch.manual_seed(7)
    layer, weight = _bnb_4bit_linear(torch.randn(64, 128))
    assert tuple(layer.weight.shape) == (4096, 1)
    wrapped = LoRALinear(layer, r=4, alpha=8, dropout=0.0, use_dora=True)
    assert (wrapped.in_features, wrapped.out_features) == (128, 64)
    assert tuple(wrapped.magnitude.shape) == (64,)
    torch.testing.assert_close(wrapped.magnitude, weight.norm(dim=1), atol=1e-4, rtol=1e-4)
    with torch.no_grad():
        nn.init.normal_(wrapped.lora_A.weight, std=0.1)
        nn.init.normal_(wrapped.lora_B.weight, std=0.1)
    x = torch.randn(2, 128)
    delta = wrapped.scaling * (wrapped.lora_B.weight @ wrapped.lora_A.weight)
    norm = (weight + delta).norm(dim=1)
    effective = (weight + delta) * (wrapped.magnitude.detach() / norm).unsqueeze(1)
    expected = x @ effective.T + layer.bias
    torch.testing.assert_close(wrapped(x), expected, atol=1e-4, rtol=1e-4)
    total, trainable = count_parameters(wrapped)
    assert total == 64 * 128 + 4 * (128 + 64) + 64 + 64
    assert trainable == 4 * (128 + 64) + 64
    plain = LoRALinear(layer, r=4, alpha=8, dropout=0.0)
    with pytest.raises(ValueError, match="quantized base cannot be merged"):
        plain.merged()
    with pytest.raises(ValueError, match="quantized base cannot be merged"):
        wrapped.merged()


def test_dora_adapter_round_trips_on_a_quantized_base(tmp_path):
    torch.manual_seed(8)
    source = torch.randn(64, 128)
    model = SingleLayer(_bnb_4bit_linear(source)[0])
    names = inject_lora(model, r=4, alpha=8, dropout=0.0, use_dora=True)
    assert names == ["proj"]
    with torch.no_grad():
        nn.init.normal_(model.proj.lora_A.weight, std=0.1)
        nn.init.normal_(model.proj.lora_B.weight, std=0.2)
        nn.init.normal_(model.proj.magnitude, std=0.3)
    x = torch.randn(2, 128)
    expected = model(x).detach()
    save_adapter(model, tmp_path / "adapter", base_model="quantized", r=4, alpha=8,
                 dropout=0.0, target_modules=names, use_dora=True)
    fresh = SingleLayer(_bnb_4bit_linear(source.clone())[0])
    assert load_adapter(fresh, tmp_path / "adapter") == names
    assert (fresh.proj.in_features, fresh.proj.out_features) == (128, 64)
    torch.testing.assert_close(fresh(x), expected, atol=1e-5, rtol=1e-5)


def test_dora_reads_a_bitsandbytes_8bit_weight():
    torch.manual_seed(9)
    layer, weight = _bnb_8bit_linear(torch.randn(8, 16))
    wrapped = LoRALinear(layer, r=2, alpha=4, dropout=0.0, use_dora=True)
    assert (wrapped.in_features, wrapped.out_features) == (16, 8)
    torch.testing.assert_close(wrapped.magnitude, weight.norm(dim=1), atol=1e-3, rtol=1e-3)
    with torch.no_grad():
        nn.init.normal_(wrapped.lora_A.weight, std=0.1)
        nn.init.normal_(wrapped.lora_B.weight, std=0.1)
    x = torch.randn(2, 16)
    delta = wrapped.scaling * (wrapped.lora_B.weight @ wrapped.lora_A.weight)
    norm = (weight + delta).norm(dim=1)
    effective = (weight + delta) * (wrapped.magnitude.detach() / norm).unsqueeze(1)
    expected = x @ effective.T + layer.bias
    torch.testing.assert_close(wrapped(x), expected, atol=1e-3, rtol=1e-3)
    with pytest.raises(ValueError, match="quantized base cannot be merged"):
        wrapped.merged()


def test_half_precision_base_keeps_a_float32_update():
    base = nn.Linear(6, 4).to(torch.bfloat16)
    wrapped = LoRALinear(base, r=2, alpha=4, dropout=0.0)
    nn.init.normal_(wrapped.lora_B.weight, std=0.3)
    output = wrapped(torch.randn(2, 6, dtype=torch.bfloat16))
    assert output.dtype == torch.bfloat16
    assert wrapped.lora_A.weight.dtype == torch.float32
    output.float().sum().backward()
    assert wrapped.lora_B.weight.grad is not None
    assert wrapped.lora_B.weight.grad.dtype == torch.float32


def test_target_selection_modes_never_pick_the_output_head():
    model = TinyModel()
    every = find_target_modules(model, "all-linear")
    assert "lm_head" not in every and "layers.0.mlp" in every and len(every) == 6
    assert find_target_modules(model, ["mlp"]) == ["layers.0.mlp", "layers.1.mlp"]
    assert find_target_modules(model, "attention") == find_target_modules(model, "auto")
    assert select_target_names(["h.0.attn.c_proj", "h.0.mlp.c_proj", "h.0.attn.c_attn"], "attention") == [
        "h.0.attn.c_proj", "h.0.attn.c_attn",
    ]
    assert select_target_names(["a.fc", "b.fc"], "auto") == ["a.fc", "b.fc"]  # no attention names
    with pytest.raises(ValueError, match="No layer matches"):
        inject_lora(TinyModel(), targets=["missing"])
    with pytest.raises(ValueError, match="at least 1"):
        inject_lora(TinyModel(), r=0)


def test_adapter_round_trip_and_strict_loading(tmp_path):
    torch.manual_seed(2)
    model = TinyModel()
    reference = TinyModel()
    reference.load_state_dict(model.state_dict())
    tokens = torch.randint(0, 16, (2, 5))
    names = inject_lora(model, r=4, alpha=8, dropout=0.0)
    _train_a_little(model, tokens)
    tuned = model(tokens).detach()
    save_adapter(model, tmp_path / "adapter", base_model="tiny", r=4, alpha=8, dropout=0.0,
                 target_modules=names)
    config = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert config["peft_type"] == "LORA" and config["r"] == 4 and config["target_modules"] == names
    assert load_adapter(reference, tmp_path / "adapter") == names
    assert torch.allclose(reference(tokens), tuned, atol=1e-6)
    merge_adapter(reference)
    assert not any(isinstance(module, LoRALinear) for module in reference.modules())
    assert torch.allclose(reference(tokens), tuned, atol=1e-5)
    with pytest.raises(ValueError, match="does not fit|shape"):
        load_adapter(TinyModel(dim=4), tmp_path / "adapter")
    with pytest.raises(ValueError, match="Cannot read"):
        load_adapter(TinyModel(), tmp_path / "missing")


def test_adapter_config_rejects_a_trained_bias(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 4, "target_modules": ["q_proj"], "lora_bias": True,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="lora_bias"):
        load_adapter(TinyModel(), tmp_path)


def test_parameter_estimate_matches_injection():
    model = TinyModel()
    names = inject_lora(model, r=3)
    shapes = {name: (8, 8) for name in names}
    assert estimate_lora_parameters(shapes, 3) == count_parameters(model)[1]

    dora_model = TinyModel()
    dora_names = inject_lora(dora_model, r=3, use_dora=True)
    dora_shapes = {name: (8, 8) for name in dora_names}
    assert estimate_lora_parameters(dora_shapes, 3, dora=True) == count_parameters(dora_model)[1]
    assert estimate_lora_parameters({"a": (8, 4), "b": (4, 2)}, 3, dora=True) == (
        3 * 12 + 8 + 3 * 6 + 4
    )


def test_peft_loads_an_adapter_written_here(tmp_path):
    pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    from tests.helpers import make_tiny_transformer

    base = make_tiny_transformer(tmp_path / "base")
    model = AutoModelForCausalLM.from_pretrained(base)
    tokens = torch.randint(0, 200, (1, 8))
    names = inject_lora(model, r=4, alpha=8, dropout=0.0)
    assert names and all("attn" in name for name in names)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            nn.init.normal_(module.lora_B.weight, std=0.2)
    model.eval()
    expected = model(tokens).logits.detach()
    save_adapter(model, tmp_path / "adapter", base_model=str(base), r=4, alpha=8, dropout=0.0,
                 target_modules=names)
    fresh = AutoModelForCausalLM.from_pretrained(base)
    assert not torch.allclose(fresh(tokens).logits, expected, atol=1e-4)
    loaded = peft.PeftModel.from_pretrained(fresh, str(tmp_path / "adapter")).eval()
    assert torch.allclose(loaded(tokens).logits, expected, atol=1e-4)
