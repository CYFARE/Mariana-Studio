"""Native LoRA/DoRA adapters for causal language models: inject, save, load and merge.

Needs only torch (plus safetensors to read or write adapter files), so adapters can be
planned, merged and inspected without Transformers or PEFT.  Adapters are stored in the PEFT
layout -- ``adapter_config.json`` next to ``adapter_model.safetensors`` -- and load in
either library.  DoRA keeps the pretrained weight's magnitude and trains only its
direction, which usually adapts better than plain LoRA at the same rank.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import torch
from torch import nn

ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"
# PEFT prefixes every adapter tensor with the attribute path of the wrapped model.
PEFT_KEY_PREFIX = "base_model.model."
TARGET_MODES = ("auto", "attention", "all-linear")
ATTENTION_TARGETS = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj", "out_proj",
    "query", "key", "value", "c_attn", "qkv_proj",
})
# The output head is usually tied to the input embedding; adapting it would make a merge
# rewrite the embedding table as well.
HEAD_NAMES = frozenset({"lm_head", "embed_out", "classifier", "score"})
# PEFT options that change the maths of the update and are not implemented here.
UNSUPPORTED_PEFT_OPTIONS = ("use_rslora", "rank_pattern", "alpha_pattern", "modules_to_save",
                          "lora_bias")
INSTALL_HINT = "pip install -r requirements-finetune.txt"


def _is_conv1d(module: nn.Module) -> bool:
    # Matched by name so that Transformers does not have to be importable.
    return type(module).__name__ == "Conv1D"


def _is_linear(module: nn.Module) -> bool:
    return isinstance(module, nn.Linear) or _is_conv1d(module)


def _is_quantized_weight(weight: torch.Tensor, module: nn.Module | None = None) -> bool:
    """Whether ``weight`` is stored quantized and cannot be read as a float matrix."""
    if getattr(weight, "is_quantized", False):
        return True
    if module is not None and hasattr(module, "W_q"):  # HQQ
        return True
    if type(weight).__module__.startswith("torchao."):
        return True
    name = type(weight).__name__
    if name == "Params4bit":
        return True
    if name == "Int8Params":
        # LLM.int8 can keep fp16 weights and quantize them per forward pass.
        return not weight.is_floating_point()
    return False


def _dequantized_weight(weight: torch.Tensor, module: nn.Module) -> torch.Tensor:
    """Read a bitsandbytes, HQQ or torchao weight as a floating tensor."""
    name = type(weight).__name__
    if name == "Params4bit":
        state = getattr(weight, "quant_state", None) or getattr(module, "quant_state", None)
        if state is None:
            if weight.data.is_floating_point():
                return weight.data  # constructed but not quantized yet
            raise ValueError(
                "This 4-bit weight has no quantization state; load the model with bitsandbytes "
                "before adding DoRA")
        try:
            from bitsandbytes.functional import dequantize_4bit
        except ImportError as error:
            raise ValueError(
                f"Reading a 4-bit weight needs bitsandbytes. Install it with: {INSTALL_HINT}"
            ) from error
        return dequantize_4bit(weight.data, state)
    if name == "Int8Params":
        if weight.data.is_floating_point():
            return weight.data
        state = getattr(module, "state", None)
        scale = getattr(state, "SCB", None)
        if scale is None:
            scale = getattr(weight, "SCB", None)
        if scale is None:
            raise ValueError(
                "This 8-bit weight has no row scales; load the model with bitsandbytes "
                "before adding DoRA")
        try:
            from bitsandbytes import functional
        except ImportError as error:
            raise ValueError(
                f"Reading an 8-bit weight needs bitsandbytes. Install it with: {INSTALL_HINT}"
            ) from error
        scale = scale.to(weight.data.device)
        if hasattr(functional, "int8_vectorwise_dequant"):
            return functional.int8_vectorwise_dequant(weight.data, scale)
        return weight.data.to(torch.float32) * scale.view(-1, 1) / 127.0
    if module is not None and hasattr(module, "W_q"):  # HQQ
        return module.dequantize()
    if type(weight).__module__.startswith("torchao."):
        return weight.dequantize()
    raise ValueError(
        f"Cannot read the quantized weight of {type(module).__name__}; load the base in "
        "fp16, bf16 or fp32 instead")


def _in_out_features(module: nn.Module) -> tuple[int, int]:
    """The layer's ``(in_features, out_features)``, even with a packed quantized weight.

    bitsandbytes packs 4-bit weights into a ``(numel // 2, 1)`` byte tensor, so the
    module's declared dimensions are the reliable source for ``nn.Linear`` layers.
    """
    if _is_conv1d(module):
        rows, columns = module.weight.shape
        return rows, columns
    in_features = getattr(module, "in_features", None)
    out_features = getattr(module, "out_features", None)
    if isinstance(in_features, int) and isinstance(out_features, int):
        return in_features, out_features
    rows, columns = module.weight.shape
    return columns, rows


class LoRALinear(nn.Module):
    """A linear layer plus a trainable low-rank update: ``base(x) + alpha / r * B(A(x))``.

    ``base`` is an ``nn.Linear`` or a GPT-2 style ``Conv1D``.  The update is kept in float32
    whatever the dtype of ``base``, so small optimizer steps are not rounded away when the
    base model is loaded in bf16 or fp16.
    """

    def __init__(self, base: nn.Module, r: int = 16, alpha: float = 32, dropout: float = 0.05,
                 use_dora: bool = False):
        super().__init__()
        if not _is_linear(base):
            raise ValueError(
                f"LoRA can wrap nn.Linear or Conv1D layers, not {type(base).__name__}; "
                "pick linear layers as targets"
            )
        if r < 1:
            raise ValueError(f"LoRA rank r must be at least 1 (got {r}); try r=8 or r=16")
        # Conv1D stores its weight as (in, out), nn.Linear as (out, in).  A
        # quantized layer may keep its weight packed, so read the declared
        # dimensions rather than the storage shape.
        self.fan_in_fan_out = _is_conv1d(base)
        in_features, out_features = _in_out_features(base)
        self.in_features = in_features
        self.out_features = out_features
        self.base = base
        self.r = int(r)
        self.alpha = alpha
        self.scaling = alpha / self.r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        device = base.weight.device
        self.lora_A = nn.Linear(in_features, self.r, bias=False, device=device, dtype=torch.float32)
        self.lora_B = nn.Linear(self.r, out_features, bias=False, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)  # the update starts at exactly zero
        self.use_dora = bool(use_dora)
        if self.use_dora:
            # DoRA's trainable magnitude starts at the pretrained row norms, so
            # the wrapped layer is exactly the base layer until A/B move.
            try:
                with torch.no_grad():
                    weight = self._base_weight_out_in()
                    magnitude = torch.linalg.vector_norm(weight, dim=1)
            except ValueError:
                raise
            except Exception as error:  # noqa: BLE001 - quantized tensors fail differently
                raise ValueError(
                    "DoRA could not read this base weight. Load the base in fp16, bf16 or "
                    "fp32, or use plain LoRA with the quantized model") from error
            self.magnitude = nn.Parameter(magnitude)
        self.is_merged = False

    def _base_weight_out_in(self) -> torch.Tensor:
        """The base weight in float32 ``(out, in)`` form, dequantized when needed."""
        weight = self.base.weight
        if _is_quantized_weight(weight, self.base):
            weight = _dequantized_weight(weight, self.base)
        if (
            not torch.is_tensor(weight) or not weight.is_floating_point()
            or weight.ndim != 2
        ):
            raise ValueError("DoRA needs a floating-point two-dimensional base weight")
        weight = weight.to(torch.float32)
        return weight.T if self.fan_in_fan_out else weight

    @property
    def weight(self) -> torch.Tensor:
        # Some architectures read ``layer.weight.dtype`` of their projections directly.
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        result = self.base(x, *args, **kwargs)
        if self.is_merged:  # the update already lives in the base weight
            return result
        update = self.lora_B(self.lora_A(self.dropout(x.to(self.lora_A.weight.dtype))))
        if not self.use_dora:
            return result + (self.scaling * update).to(result.dtype)
        # DoRA: scale the numerator by the trainable magnitude divided by the
        # base-plus-update row norm.  The norm is treated as a constant (the
        # DoRA paper's recommendation) and is computed without materialising
        # the full (out, in) delta, which matters on low-VRAM cards.
        a, b = self.lora_A.weight, self.lora_B.weight
        with torch.no_grad():
            weight = self._base_weight_out_in()
            base_sq = weight.square().sum(dim=1)
            cross = 2.0 * self.scaling * (weight @ a.T * b).sum(dim=1)
            gram = a @ a.T
            delta_sq = self.scaling ** 2 * (b @ gram * b).sum(dim=1)
            norm = (base_sq + cross + delta_sq).clamp_min(1e-12).sqrt()
        scale = (self.magnitude / norm).to(result.dtype)
        bias = self.base.bias
        base_only = result if bias is None else result - bias
        return result + (scale - 1.0) * base_only + scale * (
            self.scaling * update
        ).to(result.dtype)

    @torch.no_grad()
    def merged(self) -> nn.Module:
        """Fold the update into the base weight (once) and return the base layer."""
        if not self.is_merged:
            if _is_quantized_weight(self.base.weight, self.base):
                raise ValueError(
                    "A quantized base cannot be merged; load the base in fp16, bf16 or fp32 "
                    "without quantization and merge the adapter there")
            if self.use_dora:
                weight = self._base_weight_out_in()
                delta = self.scaling * (
                    self.lora_B.weight.float() @ self.lora_A.weight.float()
                )
                norm = torch.linalg.vector_norm(weight + delta, dim=1).clamp_min(1e-12)
                effective = (weight + delta) * (self.magnitude / norm).unsqueeze(1)
                if self.fan_in_fan_out:
                    effective = effective.T
                self.base.weight.copy_(
                    effective.to(self.base.weight.device, self.base.weight.dtype)
                )
            else:
                weight = self.base.weight
                delta = self.scaling * (self.lora_B.weight.float() @ self.lora_A.weight.float())
                if self.fan_in_fan_out:
                    delta = delta.T
                # Sum in float32 and round once, so a bf16/fp16 base loses no extra precision.
                weight.copy_((weight.float() + delta.to(weight.device)).to(weight.dtype))
            self.is_merged = True
        return self.base

    def extra_repr(self) -> str:
        return (
            f"r={self.r}, alpha={self.alpha}, fan_in_fan_out={self.fan_in_fan_out}"
            + (", dora=True" if self.use_dora else "")
        )


def _is_attention_projection(name: str) -> bool:
    parent, _, leaf = name.rpartition(".")
    if leaf in ATTENTION_TARGETS:
        return True
    # GPT-2 names both the attention output and the MLP output ``c_proj``; only the first counts.
    return leaf == "c_proj" and any(marker in parent.lower() for marker in ("attn", "attention"))


def select_target_names(names: Iterable[str], targets: str | Sequence[str] = "auto") -> list[str]:
    """Pick the LoRA targets among linear-layer names.

    Works on names alone, so a planner can apply the same rules to the tensor names of a
    safetensors header.  ``targets`` is ``"auto"``, ``"attention"``, ``"all-linear"`` or a list
    of name suffixes such as ``["q_proj", "v_proj"]``.  Output heads are never selected.
    """
    candidates = [name for name in names if name.rpartition(".")[2] not in HEAD_NAMES]
    if isinstance(targets, str):
        if targets not in TARGET_MODES:
            raise ValueError(
                f"Unknown LoRA targets {targets!r}; use one of {', '.join(TARGET_MODES)} "
                "or a list of layer name suffixes"
            )
        if targets == "all-linear":
            return candidates
        attention = [name for name in candidates if _is_attention_projection(name)]
        return attention if attention or targets == "attention" else candidates
    suffixes = [str(target) for target in targets]
    return [
        name for name in candidates
        if any(name == suffix or name.endswith("." + suffix) for suffix in suffixes)
    ]


def _find_output_head(model: nn.Module) -> nn.Module | None:
    getter = getattr(model, "get_output_embeddings", None)
    if getter is None:
        return None
    try:
        return getter()
    except (NotImplementedError, AttributeError, TypeError):  # not every architecture has one
        return None


def _list_linear_names(model: nn.Module) -> list[str]:
    """Names of the linear layers LoRA may wrap: no output head, nothing inside an adapter."""
    head = _find_output_head(model)
    wrapped = {name for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    return [
        name for name, module in model.named_modules()
        if name and _is_linear(module) and module is not head
        and name.rpartition(".")[0] not in wrapped
    ]


def find_target_modules(model: nn.Module, targets: str | Sequence[str] = "auto") -> list[str]:
    """Return the full dotted names of the layers that ``targets`` selects in ``model``."""
    return select_target_names(_list_linear_names(model), targets)


def _wrap_modules(model: nn.Module, names: Sequence[str], r: int, alpha: float, dropout: float,
                  use_dora: bool = False) -> None:
    # Build every wrapper before touching the model: a DoRA magnitude that
    # cannot be initialized (for example on an unsupported quantized weight)
    # must not leave a half-wrapped model behind.
    wrapped = []
    for name in names:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapped.append((parent, child_name, LoRALinear(
            getattr(parent, child_name), r, alpha, dropout, use_dora=use_dora,
        )))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parent, child_name, layer in wrapped:
        setattr(parent, child_name, layer)


def _require_no_adapter(model: nn.Module) -> None:
    if any(isinstance(module, LoRALinear) for module in model.modules()):
        raise ValueError("The model already has LoRA layers; call merge_adapter() before adding more")


def inject_lora(model: nn.Module, r: int = 16, alpha: float = 32, dropout: float = 0.05,
                targets: str | Sequence[str] = "auto", use_dora: bool = False) -> list[str]:
    """Freeze ``model`` and wrap its target layers in :class:`LoRALinear`; return their names."""
    if r < 1:
        raise ValueError(f"LoRA rank r must be at least 1 (got {r}); try r=8 or r=16")
    _require_no_adapter(model)
    names = find_target_modules(model, targets)
    if not names:
        leaves = sorted({name.rpartition(".")[2] for name in _list_linear_names(model)})
        if not leaves:
            raise ValueError(
                "The model has no linear layers LoRA can adapt; use full or last-layers training instead"
            )
        raise ValueError(
            f"No layer matches LoRA targets {targets!r}; use 'all-linear' or name suffixes "
            f"from this model: {', '.join(leaves[:12])}"
        )
    _wrap_modules(model, names, r, alpha, dropout, use_dora=use_dora)
    return names


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return the adapter weights under PEFT-compatible keys."""
    state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[f"{PEFT_KEY_PREFIX}{name}.lora_A.weight"] = module.lora_A.weight.detach().cpu()
            state[f"{PEFT_KEY_PREFIX}{name}.lora_B.weight"] = module.lora_B.weight.detach().cpu()
            if module.use_dora:
                state[
                    f"{PEFT_KEY_PREFIX}{name}.lora_magnitude_vector.default.weight"
                ] = module.magnitude.detach().cpu()
    return state


def _import_safetensors():
    try:
        from safetensors.torch import load_file, save_file
    except ImportError as error:
        raise ImportError(f"safetensors is not installed. Run: {INSTALL_HINT}") from error
    return load_file, save_file


def _replace_atomically(path: Path, write) -> None:
    """Run ``write(temporary_path)`` and move the result over ``path`` in one step."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_adapter(model: nn.Module, directory: str | Path, *, base_model: str, r: int, alpha: float,
                 dropout: float, target_modules: Sequence[str], extra: Mapping | None = None,
                 use_dora: bool = False) -> None:
    """Write the adapter of ``model`` to ``directory`` in the PEFT file layout.

    ``extra`` adds top-level keys to ``adapter_config.json``; PEFT ignores keys it does not
    know (with a warning), so prefer PEFT's own field names.
    """
    state = {key: value.to(torch.float32).contiguous() for key, value in lora_state_dict(model).items()}
    if not state:
        raise ValueError("The model has no LoRA layers to save; call inject_lora() first")
    dora_layers = [
        module for module in model.modules()
        if isinstance(module, LoRALinear) and module.use_dora
    ]
    wrapped = [module for module in model.modules() if isinstance(module, LoRALinear)]
    if use_dora and not dora_layers:
        raise ValueError("use_dora=True but this model has no DoRA layers; inject it with use_dora=True")
    if not use_dora and dora_layers:
        raise ValueError("This model uses DoRA; save it with use_dora=True")
    if dora_layers and len(dora_layers) != len(wrapped):
        raise ValueError("This model mixes LoRA and DoRA layers; wrap every target with one mode")
    config = {
        "use_dora": bool(use_dora),
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": str(base_model),
        "r": int(r),
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "target_modules": list(target_modules),
        "fan_in_fan_out": any(
            module.fan_in_fan_out for module in model.modules() if isinstance(module, LoRALinear)
        ),
        "bias": "none",
        "inference_mode": True,
    }
    clashes = sorted(set(extra or {}) & set(config))
    if clashes:
        raise ValueError(f"extra may not redefine adapter settings: {', '.join(clashes)}; remove those keys")
    config.update(extra or {})
    _, save_file = _import_safetensors()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Weights first: a folder only counts as an adapter once its config exists.
    _replace_atomically(
        directory / ADAPTER_WEIGHTS_NAME,
        lambda path: save_file(state, str(path), metadata={"format": "pt"}),
    )
    _replace_atomically(
        directory / ADAPTER_CONFIG_NAME,
        lambda path: path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"),
    )


def _read_adapter_config(directory: Path) -> dict:
    path = directory / ADAPTER_CONFIG_NAME
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Cannot read {path}; choose a folder written by save_adapter() or PEFT"
        ) from error
    if not isinstance(config, dict) or config.get("peft_type") != "LORA":
        raise ValueError(f"{path} does not describe a LoRA adapter; only LoRA adapters can be loaded")
    unsupported = [option for option in UNSUPPORTED_PEFT_OPTIONS if config.get(option)]
    if config.get("bias", "none") != "none":
        unsupported.append("bias")
    if unsupported:
        raise ValueError(
            f"{path} uses PEFT options Mariana cannot apply ({', '.join(unsupported)}); "
            "merge this adapter with PEFT instead"
        )
    use_dora = config.get("use_dora", False)
    if not isinstance(use_dora, bool):
        raise ValueError(f"{path} has a non-boolean use_dora setting; save the adapter again")
    targets, r = config.get("target_modules"), config.get("r")
    if not isinstance(targets, list) or not targets or not isinstance(r, int) or r < 1:
        raise ValueError(f"{path} needs a positive integer r and a list of target_modules; save the adapter again")
    return config


def _resolve_stored_targets(model: nn.Module, targets: Sequence[str]) -> list[str]:
    """Map stored targets to module names: exact names (ours) or PEFT-style suffixes."""
    targets = list(dict.fromkeys(str(target) for target in targets))
    modules = dict(model.named_modules())
    if all(target in modules and _is_linear(modules[target]) for target in targets):
        return targets
    return find_target_modules(model, targets)


def load_adapter(model: nn.Module, directory: str | Path) -> list[str]:
    """Inject the adapter stored in ``directory`` into ``model``; return the wrapped names.

    Loading is strict: every stored tensor must belong to a target layer of ``model`` and
    have the right shape, otherwise a ``ValueError`` explains the mismatch and ``model`` is
    left untouched.
    """
    directory = Path(directory)
    config = _read_adapter_config(directory)
    weights_path = directory / ADAPTER_WEIGHTS_NAME
    if not weights_path.is_file():
        raise ValueError(f"{weights_path} is missing; the adapter folder is incomplete, save it again")
    load_file, _ = _import_safetensors()
    state = load_file(str(weights_path))
    _require_no_adapter(model)
    r = config["r"]
    use_dora = bool(config.get("use_dora", False))
    names = _resolve_stored_targets(model, config["target_modules"])
    base_name = config.get("base_model_name_or_path") or "the model the adapter was trained on"
    if use_dora:
        # PEFT stores the magnitude under ``lora_magnitude_vector.default``;
        # accept the older bare ``lora_magnitude_vector`` key too.
        for name in names:
            wanted = f"{PEFT_KEY_PREFIX}{name}.lora_magnitude_vector.default.weight"
            legacy = f"{PEFT_KEY_PREFIX}{name}.lora_magnitude_vector.weight"
            if wanted not in state and legacy in state:
                state[wanted] = state.pop(legacy)
    expected: dict[str, tuple[int, ...]] = {}
    for name in names:
        layer = model.get_submodule(name)
        in_features, out_features = _in_out_features(layer)
        expected[f"{PEFT_KEY_PREFIX}{name}.lora_A.weight"] = (r, in_features)
        expected[f"{PEFT_KEY_PREFIX}{name}.lora_B.weight"] = (out_features, r)
        if use_dora:
            expected[
                f"{PEFT_KEY_PREFIX}{name}.lora_magnitude_vector.default.weight"
            ] = (out_features,)
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"The adapter in {directory} does not fit this model "
            f"(missing weights: {_preview(missing)}; unexpected weights: {_preview(unexpected)}). "
            f"Load it onto {base_name}"
        )
    for key, shape in expected.items():
        if tuple(state[key].shape) != shape:
            raise ValueError(
                f"Adapter weight {key} has shape {tuple(state[key].shape)} but this model needs "
                f"{shape}. Load the adapter onto {base_name}"
            )
    # Missing settings fall back to PEFT's own defaults.
    _wrap_modules(
        model, names, r, config.get("lora_alpha", 8), config.get("lora_dropout", 0.0),
        use_dora=use_dora,
    )
    with torch.no_grad():
        for name in names:
            layer = model.get_submodule(name)
            layer.lora_A.weight.copy_(state[f"{PEFT_KEY_PREFIX}{name}.lora_A.weight"])
            layer.lora_B.weight.copy_(state[f"{PEFT_KEY_PREFIX}{name}.lora_B.weight"])
            if use_dora:
                layer.magnitude.copy_(
                    state[f"{PEFT_KEY_PREFIX}{name}.lora_magnitude_vector.default.weight"]
                )
    return names


def _preview(keys: Sequence[str], limit: int = 3) -> str:
    if not keys:
        return "none"
    more = f" and {len(keys) - limit} more" if len(keys) > limit else ""
    return ", ".join(keys[:limit]) + more


def merge_adapter(model: nn.Module) -> nn.Module:
    """Replace every :class:`LoRALinear` in ``model`` by its merged base layer."""
    if isinstance(model, LoRALinear):
        return model.merged()
    wrapped = [(name, module) for name, module in model.named_modules() if isinstance(module, LoRALinear)]
    for name, module in wrapped:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, module.merged())
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts; tied weights count once."""
    total = trainable = 0
    for parameter in model.parameters():
        numel = _logical_numel(parameter)
        total += numel
        if parameter.requires_grad:
            trainable += numel
    return total, trainable


def _logical_numel(parameter: torch.Tensor) -> int:
    """Parameter count, unpacking bitsandbytes' packed 4-bit storage."""
    state = getattr(parameter, "quant_state", None)
    shape = getattr(state, "shape", None)
    if type(parameter).__name__ == "Params4bit" and shape is not None:
        return int(torch.Size(shape).numel())
    return int(parameter.numel())


def estimate_lora_parameters(shapes: Mapping[str, tuple[int, int]], r: int,
                             dora: bool = False) -> int:
    """Count the weights LoRA adds to layers with the given ``(out, in)`` weight shapes.

    A DoRA layer also stores one magnitude per output feature.
    """
    return sum(
        r * (first + second) + (first if dora else 0)
        for first, second in shapes.values()
    )
