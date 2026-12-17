"""Fine-tune any Hugging Face causal language model: LoRA, full, or last-N-layers.

Runs as a subprocess of Studio::

    python -m mariana.studio.finetune.trainer --config job.json

and reports progress on stdout in the line format every Studio progress view
parses (``step <n>/<total> | total <loss> | lr <lr> | tok/s <rate>``).  Expected
failures print one ``ERROR: <what to do>`` line and exit with status 1.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
import weakref
from datetime import datetime
from pathlib import Path

from . import memory
from ...memory import (MemoryPressureError, check as check_host_memory,
                       snapshot as host_memory)
from ...optim import adamw


class _LazyModule:
    """Import a module on first attribute access so CLI preflight stays fast."""

    def __init__(self, name: str):
        self._name = name
        self._module = None

    def _load(self):
        if self._module is None:
            self._module = importlib.import_module(self._name)
        return self._module

    def __getattr__(self, attribute: str):
        return getattr(self._load(), attribute)


class _LazyAttribute:
    """Resolve an attribute lazily, caching it after the first access."""

    def __init__(self, owner, name: str):
        self._owner = owner
        self._name = name
        self._value = None

    def _load(self):
        if self._value is None:
            self._value = getattr(self._owner, self._name)
        return self._value

    def __getattr__(self, attribute: str):
        return getattr(self._load(), attribute)


torch = _LazyModule("torch")
nn = _LazyAttribute(torch, "nn")


def collate(*args, **kwargs):
    """Delegate to :mod:`dataset` while keeping ``trainer.collate`` patchable."""
    from .dataset import collate as implementation

    return implementation(*args, **kwargs)


def split_examples(*args, **kwargs):
    """Delegate to :mod:`dataset` while keeping ``trainer.split_examples`` patchable."""
    from .dataset import split_examples as implementation

    return implementation(*args, **kwargs)

METADATA_NAME = "mariana-finetune.json"
METHODS = ("lora", "full", "last_layers")
FINAL_NORM_NAMES = frozenset({
    "ln_f", "norm", "final_layer_norm", "final_norm", "norm_f", "layer_norm", "final_layernorm",
})
DEFAULTS = {
    "method": "lora",
    "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "auto",
             "use_dora": False},
    "trainable_layers": 2,
    "steps": 200, "batch": 4, "grad_accum": 1, "lr": 2e-4, "warmup": 10,
    "weight_decay": 0.0, "block_size": 256, "eval_every": 50, "eval_batches": 8,
    "log_every": 0, "seed": 0, "device": "auto", "precision": "auto",
    "quantization": "auto", "auto_memory": True, "parameters": 0,
    "max_tokens": 20_000_000, "max_examples": 500_000, "loss_chunk": 256,
    "chunked_logits": True,
    "gradient_checkpointing": False, "merge": True, "train_on": "assistant",
    "allow_download": False, "pause_file": None,
}
QUANTIZATION_MODES = ("auto", "none", "4bit", "8bit")


class TrainerError(Exception):
    """An expected failure with a message the user can act on."""


def say(message: str) -> None:
    print(message, flush=True)


def load_config(path: str) -> dict:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TrainerError(f"Cannot read the job file {path}: {error}") from error
    if not isinstance(raw, dict):
        raise TrainerError("The job file must contain a JSON object")
    lora = raw.get("lora") or {}
    if not isinstance(lora, dict):
        raise TrainerError("lora must be a JSON object")
    data = raw.get("data") or {}
    if not isinstance(data, dict):
        raise TrainerError("data must be a JSON object")
    chat_files = data.get("chat_files") or []
    if not isinstance(chat_files, list):
        raise TrainerError("data.chat_files must be a list")
    config = {**DEFAULTS, **raw}
    config["lora"] = {**DEFAULTS["lora"], **lora}
    config["data"] = {"corpus": data.get("corpus"), "chat_files": list(chat_files)}
    for key in ("chunked_logits", "auto_memory", "gradient_checkpointing", "merge",
                "allow_download"):
        value = config.get(key, DEFAULTS.get(key, False))
        if isinstance(value, str):
            value = value.strip().lower() in {"1", "true", "yes", "on"}
        config[key] = bool(value)
    dora = config["lora"].get("use_dora", False)
    if isinstance(dora, str):
        dora = dora.strip().lower() in {"1", "true", "yes", "on"}
    config["lora"]["use_dora"] = bool(dora)
    if not config.get("base") or not config.get("output"):
        raise TrainerError("The job file needs both a base model and an output folder")
    if config["method"] not in METHODS:
        raise TrainerError(f"Unknown method {config['method']!r}; use lora, full, or last_layers")
    if config["train_on"] not in {"assistant", "all"}:
        raise TrainerError("train_on must be assistant or all")
    if config["precision"] not in {"auto", "fp32", "bf16", "fp16"}:
        raise TrainerError("precision must be auto, fp32, bf16 or fp16")
    if config["quantization"] not in QUANTIZATION_MODES:
        raise TrainerError("quantization must be auto, none, 4bit or 8bit")
    if config["method"] != "lora" and config["quantization"] not in {"auto", "none"}:
        raise TrainerError("4-bit and 8-bit quantization need the LoRA method")
    if config["lora"]["use_dora"] and config["method"] != "lora":
        raise TrainerError("DoRA needs the LoRA method; choose LoRA first")
    try:
        for key in ("steps", "batch", "grad_accum", "block_size", "eval_every", "eval_batches",
                    "warmup", "log_every", "seed", "trainable_layers", "parameters",
                    "max_tokens", "max_examples", "loss_chunk"):
            config[key] = int(config[key])
        for key in ("lr", "weight_decay"):
            config[key] = float(config[key])
        config["lora"]["r"] = int(config["lora"]["r"])
        config["lora"]["alpha"] = float(config["lora"]["alpha"])
        config["lora"]["dropout"] = float(config["lora"]["dropout"])
    except (TypeError, ValueError) as error:
        raise TrainerError(f"A numeric setting in the job file is not a number: {error}") from error
    if config["steps"] < 1 or config["batch"] < 1 or config["grad_accum"] < 1:
        raise TrainerError("steps, batch and grad_accum must each be at least 1")
    if config["eval_every"] < 1 or config["eval_batches"] < 1:
        raise TrainerError("eval_every and eval_batches must each be at least 1")
    if config["warmup"] < 0:
        raise TrainerError("warmup must be zero or greater")
    if config["log_every"] < 0:
        raise TrainerError("log_every must be zero or greater")
    if config["trainable_layers"] < 1:
        raise TrainerError("trainable_layers must be at least 1")
    if config["lora"]["r"] < 1:
        raise TrainerError("LoRA rank must be at least 1")
    if not math.isfinite(config["lora"]["alpha"]) or config["lora"]["alpha"] <= 0:
        raise TrainerError("LoRA alpha must be greater than zero")
    if (
        not math.isfinite(config["lora"]["dropout"])
        or not 0.0 <= config["lora"]["dropout"] <= 1.0
    ):
        raise TrainerError("LoRA dropout must be between 0 and 1")
    if not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0:
        raise TrainerError("weight_decay must be zero or greater")
    if not math.isfinite(config["lr"]) or config["lr"] <= 0:
        raise TrainerError("lr must be greater than zero")
    if config["block_size"] < 8:
        raise TrainerError("block_size must be at least 8 tokens")
    if config["max_tokens"] < 1_000 or config["max_examples"] < 1:
        raise TrainerError("max_tokens must be at least 1000 and max_examples at least 1")
    if config["loss_chunk"] < 16:
        raise TrainerError("loss_chunk must be at least 16 tokens")
    config["loss_chunk"] = max(16, min(config["loss_chunk"], config["block_size"]))
    return config


def check_paths(config: dict) -> tuple[str, Path]:
    """Refuse to write into the base model; return ``(base, output)``."""
    base = str(config["base"])
    output = Path(config["output"]).expanduser().resolve()
    base_path = Path(base).expanduser()
    if base_path.exists():
        base_path = base_path.resolve()
        if output == base_path or base_path in output.parents:
            raise TrainerError(
                "The output folder is the base model or inside it; choose a separate folder so "
                "the base stays untouched"
            )
        base = str(base_path)
    return base, output


def import_transformers():
    try:
        import transformers
    except ImportError as error:
        raise TrainerError(
            "Transformers is not installed. Run: pip install -r requirements-finetune.txt"
        ) from error
    transformers.logging.set_verbosity_error()
    return transformers


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def base_parameter_count(base: str) -> int:
    """Parameter count from safetensors headers, or 0 when it cannot be known."""
    path = Path(base)
    if not path.is_dir():
        return 0
    try:
        from ..models.catalog import safetensors_summary, transformers_weights
    except ImportError:
        return 0
    total = 0
    for weight in transformers_weights(path):
        if weight.suffix == ".safetensors":
            total += int(safetensors_summary(weight).get("parameters") or 0)
    return total


def model_context_limit(base: str) -> int:
    try:
        config = json.loads((Path(base) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    try:
        return int(config.get("max_position_embeddings") or config.get("n_positions") or 0)
    except (TypeError, ValueError):
        return 0


def load_pretrained(loader, base: str, local_only: bool, dtype,
                    quantization: str = "none", compute_dtype=None, device=None):
    """``from_pretrained`` across Transformers versions and the quantized path."""
    options: dict = {"local_files_only": local_only}
    if quantization in {"4bit", "8bit"}:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as error:
            raise TrainerError(
                "Quantized fine-tuning needs a Transformers build with bitsandbytes support. "
                "Run: pip install -r requirements-finetune.txt") from error
        if quantization == "4bit":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype or torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        if device is not None and _has_module("accelerate"):
            options["device_map"] = {"": str(device)}
        # Quantized weights are stored packed, but the embeddings, norms and head
        # stay floating point and decide the activation dtype.  Loading them in
        # the compute dtype keeps activations out of fp32; bitsandbytes also
        # adopts the input dtype, so fp32 would quietly undo the low-VRAM dtype.
        options["dtype"] = compute_dtype or torch.bfloat16
    else:
        options["dtype"] = dtype
    if _has_module("accelerate"):
        # Stream safetensors into the model instead of keeping a second full
        # host copy; this matters for a large base on a low-RAM machine.
        options.setdefault("low_cpu_mem_usage", True)
    try:
        try:
            return loader.from_pretrained(base, **options)
        except TypeError as error:
            if "dtype" in options:
                options["torch_dtype"] = options.pop("dtype")
                return loader.from_pretrained(base, **options)
            raise TrainerError(
                f"This Transformers build cannot load the model with these settings: {error}") from error
    except OSError as error:
        hint = "" if not local_only else " Download it in Studio (Models → Discover) first."
        raise TrainerError(f"Cannot load the base model {base}: {error}.{hint}") from error
    except ValueError as error:
        raise TrainerError(f"Cannot load the base model {base}: {error}") from error


def resolve_precision(requested: str, device) -> str:
    """bf16 where supported, fp16 on older CUDA cards, fp32 on CPU/MPS."""
    if requested == "fp32":
        return "fp32"
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return "bf16"
        if requested == "bf16":
            say("bf16 is not supported on this device; using fp16")
        return "fp16"
    if requested in {"bf16", "fp16"}:
        say(f"{requested} needs a CUDA GPU; using fp32 on {device.type}")
    return "fp32"


def precision_dtype(precision: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)


def amp_needs_scaling(precision: str, quantization: str, compute_dtype: torch.dtype) -> bool:
    """Whether the step needs a ``GradScaler``.

    A quantized run computes in its bitsandbytes dtype whatever the requested
    precision says, so fp16 compute must be scaled even when the user picked
    fp32 (for example on a card without bf16).
    """
    if quantization != "none":
        return compute_dtype == torch.float16
    return precision == "fp16"


def find_layer_stack(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """The ``ModuleList`` holding the transformer blocks: the one with the most parameters."""
    best_name, best, best_size = "", None, -1
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            size = sum(parameter.numel() for parameter in module.parameters())
            if size > best_size:
                best_name, best, best_size = name, module, size
    if best is None:
        raise TrainerError("Could not find the transformer layers of this model; use LoRA instead")
    return best_name, best


def unfreeze_last_layers(model: nn.Module, count: int) -> int:
    """Train only the last ``count`` blocks and the final norm; return how many blocks."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    name, stack = find_layer_stack(model)
    count = max(1, min(count, len(stack)))
    for block in list(stack)[-count:]:
        for parameter in block.parameters():
            parameter.requires_grad_(True)
    parent = model.get_submodule(name.rpartition(".")[0]) if "." in name else model
    for child_name, child in parent.named_children():
        if child_name in FINAL_NORM_NAMES:
            for parameter in child.parameters():
                parameter.requires_grad_(True)
    return count


def build_examples(tokenizer, config: dict):
    """Tokenize data into a compact store, streaming instead of loading it twice."""
    from .dataset import (
        ExampleBuilder, encode_chat, iter_chat_examples, iter_text_blocks,
    )

    data = config["data"]
    block_size = config["block_size"]
    builder = ExampleBuilder(config["max_tokens"], config["max_examples"])
    chat_count = text_count = 0
    if data["chat_files"]:
        for messages in iter_chat_examples(data["chat_files"]):
            if builder.full:
                break
            example = encode_chat(tokenizer, messages, config["train_on"], block_size)
            if example is not None and builder.add(example):
                chat_count += 1
    if data["corpus"] and not builder.full:
        if not Path(data["corpus"]).is_file():
            raise TrainerError(f"The prepared corpus {data['corpus']} does not exist")
        remaining = max(0, config["max_tokens"] - builder.tokens)
        for block in iter_text_blocks(tokenizer, data["corpus"], block_size, remaining):
            if not builder.add(block):
                break
            text_count += 1
    examples = builder.build()
    if not len(examples):
        raise TrainerError(
            "No training examples were found. Provide a folder with text files, or JSONL chat "
            "data with messages / prompt+completion / instruction+output rows"
        )
    tokens = builder.tokens
    say(f"Data: {len(examples):,} examples | {tokens:,} tokens | "
        f"{chat_count:,} chat | {text_count:,} text blocks")
    if builder.skipped or builder.full:
        say(f"Data: stopped at the memory cap ({config['max_tokens']:,} tokens / "
            f"{config['max_examples']:,} examples); raise it to use more of a large dataset")
    return examples, {"examples": len(examples), "tokens": tokens,
                      "chat_examples": chat_count, "text_blocks": text_count,
                      "capped": bool(builder.skipped or builder.full)}


# Models whose ``forward`` adds a logit transform on top of the LM head must
# keep the full-logits path.  A structural check catches the common cases; a
# model that fails while trying the chunked path is remembered here.
_CHUNKED_HEAD_UNSUPPORTED: "weakref.WeakSet[nn.Module]" = weakref.WeakSet()


def _chunked_head(model: nn.Module):
    """Return ``(backbone, lm_head)`` when logits are exactly ``head(backbone(x))``."""
    config = getattr(model, "config", None)
    if config is None or getattr(config, "is_encoder_decoder", False):
        return None
    for name in ("final_logit_softcapping", "logit_softcapping", "logits_soft_cap"):
        if getattr(config, name, None) not in (None, 0, 0.0):
            return None
    for name in ("logit_scale", "final_logit_softcapping", "logit_softcapping"):
        if getattr(model, name, None) is not None:
            return None
    base = getattr(model, "base_model", None)
    if base is None or base is model or not isinstance(base, nn.Module):
        return None
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if callable(getter) else None
    if not isinstance(head, nn.Module):
        return None
    return base, head


def _chunked_loss(model, base, head, batch: dict, autocast: bool, device,
                  autocast_dtype: torch.dtype, chunk_tokens: int) -> tuple[torch.Tensor, int]:
    """Cross-entropy without materialising the full sequence-by-vocabulary logits."""
    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast):
        output = base(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            use_cache=False, return_dict=True,
        )
    hidden = getattr(output, "last_hidden_state", None)
    if hidden is None and isinstance(output, (tuple, list)):
        hidden = output[0]
    if not torch.is_tensor(hidden) or hidden.ndim != 3:
        raise TypeError("the backbone did not return a hidden-state tensor")
    from .dataset import IGNORE_INDEX

    hidden = hidden[:, :-1]
    targets = batch["labels"][:, 1:]
    supervised = int((targets != IGNORE_INDEX).sum())
    if supervised == 0:
        return hidden.sum() * 0.0, 0
    positions = hidden.shape[1]
    chunk = max(16, int(chunk_tokens))
    total = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for start in range(0, positions, chunk):
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast):
            part = head(hidden[:, start:start + chunk])
        part = part.float().reshape(-1, part.shape[-1])
        target = targets[:, start:start + chunk].reshape(-1)
        total = total + torch.nn.functional.cross_entropy(
            part, target, ignore_index=IGNORE_INDEX, reduction="sum")
    return total / supervised, supervised


def _full_logits_loss(model, batch: dict, autocast: bool, device,
                      autocast_dtype: torch.dtype,
                      chunk_tokens: int) -> tuple[torch.Tensor, int]:
    """Portable loss for models that need their own forward (softcaps, wrappers)."""
    from .dataset import IGNORE_INDEX

    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast):
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logits = logits[:, :-1]
    targets = batch["labels"][:, 1:]
    supervised = int((targets != IGNORE_INDEX).sum())
    if supervised == 0:
        return logits.sum() * 0.0, 0
    positions = logits.shape[1]
    chunk = max(16, int(chunk_tokens))
    total = torch.zeros((), dtype=torch.float32, device=logits.device)
    for start in range(0, positions, chunk):
        part = logits[:, start:start + chunk].float().reshape(-1, logits.shape[-1])
        target = targets[:, start:start + chunk].reshape(-1)
        total = total + torch.nn.functional.cross_entropy(
            part, target, ignore_index=IGNORE_INDEX, reduction="sum")
    return total / supervised, supervised


def compute_loss(model, batch: dict, autocast: bool, device,
                 autocast_dtype: torch.dtype | None = None,
                 chunk_tokens: int = 256, chunked: bool | None = None) -> tuple[torch.Tensor, int]:
    """Next-token cross-entropy in float32, computed one slice at a time.

    When the backbone and LM head are plain, the head is applied per slice too,
    so the full ``[batch, sequence, vocab]`` logits never exist at once.  This
    is the largest single activation saving on a low-VRAM card.  A model with
    its own logit transform (softcap, scale, multimodal wrapper) keeps the
    portable full-logits path, as does any failure in the fast path.
    """
    if autocast_dtype is None:
        autocast_dtype = torch.bfloat16
    if chunked is not False and model not in _CHUNKED_HEAD_UNSUPPORTED:
        parts = _chunked_head(model)
        if parts is not None:
            try:
                return _chunked_loss(
                    model, parts[0], parts[1], batch, autocast, device,
                    autocast_dtype, chunk_tokens,
                )
            except (TypeError, AttributeError, ValueError):
                _CHUNKED_HEAD_UNSUPPORTED.add(model)
                say("Memory: chunked LM-head loss is unsupported for this model; "
                    "using full logits")
    return _full_logits_loss(model, batch, autocast, device, autocast_dtype, chunk_tokens)


def evaluate(model, examples, config: dict, pad_id: int, autocast: bool, device,
             autocast_dtype: torch.dtype | None = None) -> float | None:
    with torch.no_grad():
        return _evaluate(model, examples, config, pad_id, autocast, device, autocast_dtype)


def _evaluate(model, examples, config: dict, pad_id: int, autocast: bool, device,
              autocast_dtype: torch.dtype | None) -> float | None:
    if not examples:
        return None
    if autocast_dtype is None:
        autocast_dtype = torch.bfloat16
    model.eval()
    total = weight = 0.0
    size = max(1, config["batch"])
    start = done = 0
    try:
        while start < len(examples) and done < config["eval_batches"]:
            chunk = examples[start:start + size]
            batch = collate(chunk, pad_id)
            try:
                batch = {key: value.to(device) for key, value in batch.items()}
                loss, supervised = compute_loss(
                    model, batch, autocast, device, autocast_dtype, config["loss_chunk"],
                    chunked=config.get("chunked_logits", True))
            except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                if (not isinstance(error, torch.cuda.OutOfMemoryError)
                        and "out of memory" not in str(error).lower()):
                    raise
                torch.cuda.empty_cache()
                if size > 1:
                    # Retry the same examples at a smaller size; advancing the
                    # index here would evaluate the earlier rows twice and skip
                    # the tail of the validation set.
                    size = max(1, size // 2)
                    say(f"Memory: validation batch reduced to {size}")
                    continue
                say("Warning: validation skipped because the GPU is out of memory")
                return None
            total += float(loss) * supervised
            weight += supervised
            start += len(chunk)
            done += 1
    finally:
        model.train()
    return total / weight if weight else None


def learning_rate(step: int, config: dict) -> float:
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < config["warmup"]:
        return config["lr"] * (step + 1) / max(config["warmup"], 1)
    progress = (step - config["warmup"]) / max(config["steps"] - config["warmup"], 1)
    return config["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def microbatch_sum(loss, supervised: int):
    """Token-sum for a microbatch whose ``loss`` is a token-mean."""
    return loss * max(int(supervised), 0)


def normalise_accumulated_grads(parameters, supervised: int, scale: float = 1.0) -> None:
    """Turn scaled token sums into the token-weighted mean gradient.

    ``scale`` is the divisor applied to each microbatch during backward.  It
    keeps fp16 gradients near the old mean-loss magnitude and cancels exactly
    in this normalisation.
    """
    factor = float(scale) / max(int(supervised), 1)
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(factor)


def rebuild_for_context_limit(config: dict, tokenizer, limit):
    """Re-tokenize at the loaded model's limit when the pre-scan could not read it.

    ``build_examples`` runs before the weights load so a huge model is not
    downloaded just to fail on empty data.  A Hub model or a config without a
    position-limit field returns ``0`` there, so the limit discovered after
    loading must rebuild the examples instead of leaving over-long rows.
    """
    if not limit or config["block_size"] <= int(limit):
        return None
    config["block_size"] = int(limit)
    examples, data_stats = build_examples(tokenizer, config)
    training, validation = split_examples(examples, seed=config["seed"])
    return data_stats, training, validation


def prepare_output(output: Path) -> Path:
    """Return an empty staging folder next to ``output``; refuse to clobber foreign folders."""
    if output.exists():
        if not output.is_dir() or (any(output.iterdir()) and not (output / METADATA_NAME).exists()):
            raise TrainerError(
                f"{output} already exists and was not written by Mariana; choose another name"
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.{os.getpid()}.tmp"
    # A cancelled or killed run leaves its staging folder behind; it can never
    # be published, so clear stale siblings before creating this run's folder.
    for stale in output.parent.glob(f".{output.name}.*.tmp"):
        if stale != staging:
            shutil.rmtree(stale, ignore_errors=True)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    return staging


def publish(staging: Path, output: Path) -> None:
    """Swap the finished staging folder into place."""
    if output.exists():
        shutil.rmtree(output)
    os.replace(staging, output)


def _oom_error(quantization: str = "none", dora: bool = False) -> TrainerError:
    advice = []
    if quantization == "none":
        advice.append("4-bit quantization (QLoRA)")
    elif quantization == "8bit":
        advice.append("4-bit quantization instead of 8-bit")
    if dora:
        advice.append("plain LoRA instead of DoRA")
    advice.extend(["a smaller base model", "a shorter context"])
    options = advice[0] if len(advice) == 1 else ", ".join(advice[:-1]) + f", or {advice[-1]}"
    return TrainerError(
        "The GPU ran out of memory even at batch 1 with gradient checkpointing. "
        f"Use {options}, then start again."
    )


def run(config: dict) -> int:
    base, output = check_paths(config)
    # Cheap preflight checks run before Transformers/tokenizer loading so a
    # mistyped path or an empty corpus fails in a fraction of a second.
    data = config.get("data") or {}
    chat_files = data.get("chat_files") or []
    corpus = data.get("corpus")
    if not config.get("allow_download") and not Path(base).exists():
        raise TrainerError(
            f"Cannot load the base model {base}: no such folder. Check the path or download it first")
    if not chat_files and corpus:
        corpus_path = Path(corpus)
        if not corpus_path.is_file():
            raise TrainerError(f"The prepared corpus {corpus} does not exist")
        if corpus_path.stat().st_size == 0:
            raise TrainerError(
                "No training examples were found. Provide a folder with text files, or JSONL chat "
                "data with messages / prompt+completion / instruction+output rows")
    transformers = import_transformers()
    from ...device import configure_training, describe, empty_cache, pick_device

    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    device = pick_device(config["device"])
    configure_training(device)
    say(describe(device))
    precision = resolve_precision(config["precision"], device)
    method = config["method"]
    local_only = not config["allow_download"]

    parameters = int(config.get("parameters") or 0) or base_parameter_count(base)
    vram = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
    if parameters:
        # Weights are loaded on the host before any ``.to(device)``, so even a
        # GPU run needs one full host copy.  Refuse before swap turns a slow load
        # into a frozen desktop.
        host_bytes = parameters * (4 if method != "lora" else 2)
        info = host_memory()
        available = (int(info.get("available") or 0)
                     if info.get("source") == "/proc/meminfo" else 0)
        try:
            check_host_memory(
                host_bytes, what=f"Loading {Path(base).name}",
                available=available,
                suggestions=("Close large applications, choose a smaller or quantized base "
                             "model, or enable 4-bit QLoRA."))
        except MemoryPressureError as error:
            raise TrainerError(str(error)) from error
    quantize_available = device.type == "cuda" and _has_module("bitsandbytes")
    quantization = config["quantization"]
    memory_plan = None
    if config["auto_memory"] and device.type == "cuda":
        preferred = precision if precision != "fp32" else (
            "bf16" if torch.cuda.is_bf16_supported() else "fp16")
        tuned = memory.auto_tune(
            parameters, vram=vram, method=method, precision=preferred,
            quantization=quantization, batch=config["batch"],
            grad_accum=config["grad_accum"], block_size=config["block_size"],
            quantize_available=quantize_available,
        )
        config["batch"] = tuned["batch"]
        config["grad_accum"] = tuned["grad_accum"]
        config["block_size"] = tuned.get("block_size", config["block_size"])
        config["gradient_checkpointing"] = tuned["gradient_checkpointing"]
        quantization = tuned["quantization"]
        memory_plan = tuned
        for note in tuned["notes"]:
            say(f"Memory: {note}")
        say(f"Memory: {memory.describe_bytes(tuned['estimate']['weights'])} weights | "
            f"~{memory.describe_bytes(tuned['estimate']['total'])} estimated peak | "
            f"batch {config['batch']} × {config['grad_accum']} | "
            f"{vram / memory.GIB:.1f} GB VRAM")
    elif quantization == "auto":
        quantization = "none"
    if method != "lora":
        if quantization != "none":
            say("Quantization only applies to LoRA; it was turned off")
        quantization = "none"
    if quantization != "none":
        if device.type != "cuda":
            raise TrainerError(
                "4-bit and 8-bit fine-tuning need a CUDA GPU; choose Precision FP32 or BF16 instead")
        if not _has_module("bitsandbytes"):
            raise TrainerError(
                "Quantized fine-tuning needs bitsandbytes. Run: "
                "pip install -r requirements-finetune.txt")
        if not _has_module("accelerate"):
            say("Note: installing accelerate improves quantized model placement: "
                "pip install accelerate")
        if precision == "fp32":
            say("Quantized LoRA computes in bf16/fp16 while the adapter weights stay float32")
        compute_dtype = precision_dtype(
            precision if precision != "fp32" else ("bf16" if torch.cuda.is_bf16_supported() else "fp16"))
    else:
        compute_dtype = precision_dtype(precision)
    autocast = precision != "fp32" and method != "lora"
    chunked_logits = bool(config.get("chunked_logits", True))
    load_dtype = (None if quantization != "none"
                  else (precision_dtype(precision) if method == "lora" else torch.float32))

    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(base, local_files_only=local_only)
    except (OSError, ValueError) as error:
        hint = "" if not local_only else " Download it in Studio (Models → Discover) first."
        raise TrainerError(f"Cannot load the tokenizer of {base}: {error}.{hint}") from error
    tokenizer.model_max_length = int(1e30)  # blocks are cut here, not by the tokenizer
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    limit = model_context_limit(base)
    if limit and config["block_size"] > limit:
        say(f"block_size reduced to the model's limit of {limit} tokens")
        config["block_size"] = limit

    # Data is checked and tokenized before the weights are loaded: a huge base
    # model should not cost minutes of download/load just to fail on empty data.
    examples, data_stats = build_examples(tokenizer, config)
    training, validation = split_examples(examples, seed=config["seed"])
    per_step = config["batch"] * config["grad_accum"]
    say(f"One epoch ≈ {max(1, math.ceil(len(training) / per_step)):,} steps "
        f"({len(training):,} training / {len(validation):,} validation examples)")

    try:
        model = load_pretrained(
            transformers.AutoModelForCausalLM, base, local_only, load_dtype,
            quantization=quantization, compute_dtype=compute_dtype, device=device,
        )
    except torch.cuda.OutOfMemoryError as error:
        empty_cache(device)
        raise TrainerError(
            "The base model did not fit in VRAM. Enable 4-bit quantization, use a smaller "
            "base model, or close other GPU applications") from error
    except RuntimeError as error:
        if "out of memory" in str(error).lower():
            empty_cache(device)
            raise TrainerError(
                "The base model did not fit in VRAM. Enable 4-bit quantization, use a smaller "
                "base model, or close other GPU applications") from error
        raise TrainerError(f"Cannot load the base model {base}: {error}") from error
    if quantization == "none":
        try:
            model.to(device)
        except torch.cuda.OutOfMemoryError as error:
            empty_cache(device)
            raise TrainerError(
                "The base model did not fit in VRAM. Enable 4-bit quantization, use a smaller "
                "base model, or close other GPU applications") from error
    elif not _has_module("accelerate"):
        try:
            model.to(device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            empty_cache(device)
            raise TrainerError(
                "Could not place the quantized model on the GPU. Install accelerate "
                "(pip install accelerate) or choose a smaller base model") from error
    limit = getattr(model.config, "max_position_embeddings", None) or getattr(
        model.config, "n_positions", None)
    rebuilt = rebuild_for_context_limit(config, tokenizer, limit)
    if rebuilt is not None:
        data_stats, training, validation = rebuilt
        say(f"block_size reduced to the model's limit of {config['block_size']} tokens")
        say(f"One epoch ≈ {max(1, math.ceil(len(training) / per_step)):,} steps "
            f"({len(training):,} training / {len(validation):,} validation examples)")
    model.config.use_cache = False

    from .lora import (
        count_parameters, inject_lora, load_adapter, merge_adapter, save_adapter,
    )

    lora_names: list[str] = []
    if method == "lora":
        try:
            lora_names = inject_lora(
                model, config["lora"]["r"], config["lora"]["alpha"], config["lora"]["dropout"],
                config["lora"]["targets"], use_dora=config["lora"]["use_dora"],
            )
        except ValueError as error:
            raise TrainerError(str(error)) from error
    elif method == "last_layers":
        trained = unfreeze_last_layers(model, config["trainable_layers"])
        say(f"Training the last {trained} transformer block(s)")
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(True)

    def enable_checkpointing() -> bool:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            try:
                model.gradient_checkpointing_enable()
            except (ValueError, NotImplementedError):
                return False
        except (ValueError, NotImplementedError):
            return False
        if method != "full" and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()  # frozen inputs would cut the graph otherwise
        return True

    if config["gradient_checkpointing"]:
        if not enable_checkpointing():
            say("This architecture does not support gradient checkpointing; continuing without it")
    if chunked_logits and _chunked_head(model) is not None:
        say("Memory: chunked LM-head loss avoids full-sequence logits")
    if device.type == "cuda":
        empty_cache(device)  # release load-time allocations before training
    total, trainable = count_parameters(model)
    say(f"Parameters: {total / 1e6:.2f}M total | {trainable / 1e6:.2f}M trainable "
        f"({100.0 * trainable / max(total, 1):.2f}%)")
    if trainable == 0:
        raise TrainerError("Nothing is trainable with these settings; choose another method")

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_options = dict(
        lr=config["lr"], weight_decay=config["weight_decay"], betas=(0.9, 0.999),
    )
    # Fused AdamW keeps its moments in one kernel and needs less temporary
    # memory than the foreach path, which matters on a small card.
    optimizer = adamw(
        parameters, fused=device.type == "cuda", **optimizer_options,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and amp_needs_scaling(
            precision, quantization, compute_dtype)),
    )
    sampler = random.Random(config["seed"])
    steps = config["steps"]
    log_every = config["log_every"] or (1 if steps <= 50 else max(1, steps // 100))
    pause_file = config.get("pause_file")
    model.train()
    window_loss = window_count = window_tokens = 0
    window_started = time.time()
    train_loss = val_loss = None
    from .dataset import iter_batches

    completed = 0
    paused = False
    oom_events = 0
    batches = iter_batches(training, config["batch"], sampler)
    while completed < steps:
        rate = learning_rate(completed, config)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        step_sum = 0.0
        step_supervised = 0
        micro = 0
        accum = max(1, config["grad_accum"])
        # Keep each backward near the old mean-loss magnitude while still
        # accumulating token sums; the step normalisation cancels this scale.
        grad_scale = max(1, int(config.get("block_size", 1))) * accum
        restart = False
        while micro < accum:
            indices = next(batches)
            try:
                batch = collate([training[index] for index in indices], pad_id)
                batch = {key: value.to(device) for key, value in batch.items()}
                loss, supervised = compute_loss(
                    model, batch, autocast, device, compute_dtype, config["loss_chunk"],
                    chunked=chunked_logits,
                )
                if not torch.isfinite(loss):
                    raise TrainerError(
                        "The loss became infinite or NaN. Lower the learning rate, or use fp32 precision")
                # Accumulate token sums; dividing each microbatch mean by
                # ``accum`` would weight short and long microbatches equally
                # and make the objective depend on the accumulation setting.
                micro_sum = microbatch_sum(loss, supervised)
                scaled = micro_sum / grad_scale
                if scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                window_tokens += int(batch["attention_mask"].sum())
                step_sum += float(micro_sum.detach())
                step_supervised += int(supervised)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                if (not isinstance(error, torch.cuda.OutOfMemoryError)
                        and "out of memory" not in str(error).lower()):
                    raise
                empty_cache(device)
                optimizer.zero_grad(set_to_none=True)
                oom_events += 1
                if oom_events > 8:
                    raise _oom_error(quantization, bool(config["lora"]["use_dora"])) from error
                if config["batch"] > 1:
                    previous = config["batch"]
                    config["batch"] = max(1, config["batch"] // 2)
                    config["grad_accum"] = max(1, min(4096, config["grad_accum"] * 2))
                    batches = iter_batches(training, config["batch"], sampler)
                    say(f"Memory: out of memory; micro-batch {previous} -> {config['batch']}, "
                        f"accumulation -> {config['grad_accum']}; restarting the step")
                    restart = True
                    break
                if not config["gradient_checkpointing"]:
                    config["gradient_checkpointing"] = True
                    if enable_checkpointing():
                        say("Memory: out of memory; enabled gradient checkpointing; restarting the step")
                    restart = True
                    break
                raise _oom_error(quantization, bool(config["lora"]["use_dora"])) from error
            micro += 1
        if restart:
            continue
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            normalise_accumulated_grads(parameters, step_supervised, grad_scale)
            nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            normalise_accumulated_grads(parameters, step_supervised, grad_scale)
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        completed += 1
        train_loss = step_sum / max(step_supervised, 1)
        window_loss += train_loss
        window_count += 1
        if completed % log_every == 0 or completed == steps:
            elapsed = max(time.time() - window_started, 1e-6)
            say(f"step {completed}/{steps} | total {window_loss / window_count:.4f} | "
                f"lr {rate:.2e} | tok/s {window_tokens / elapsed:.0f}")
            window_loss = window_count = window_tokens = 0
            window_started = time.time()
        if pause_file and os.path.exists(pause_file):
            paused = True
        if completed % config["eval_every"] == 0 or completed == steps or paused:
            measured = evaluate(model, validation, config, pad_id, autocast, device, compute_dtype)
            if measured is not None:
                val_loss = measured
                say(f"VAL step {completed}: total {measured:.4f} | ppl {math.exp(min(measured, 50)):.2f}")
        if paused:
            break

    staging = prepare_output(output)
    try:
        metadata = {
            "base": base, "method": method, "steps_completed": completed, "steps_planned": steps,
            "train_loss": train_loss, "val_loss": val_loss, "paused": paused,
            "created": datetime.now().isoformat(timespec="seconds"),
            "data": data_stats, "parameters": {"total": total, "trainable": trainable},
            "precision": precision, "quantization": quantization,
            "batch": config["batch"], "grad_accum": config["grad_accum"],
            "gradient_checkpointing": bool(config["gradient_checkpointing"]),
        }
        if memory_plan is not None:
            metadata["memory"] = {
                "estimated_peak": memory_plan["estimate"]["total"],
                "fits": memory_plan["fits"], "notes": memory_plan["notes"],
            }
        merge_error = None
        if method == "lora":
            metadata["lora"] = {**config["lora"], "target_modules": len(lora_names),
                                "merged": bool(config["merge"])}
            save_adapter(
                model, staging / "adapter", base_model=base, r=config["lora"]["r"],
                alpha=config["lora"]["alpha"], dropout=config["lora"]["dropout"],
                target_modules=lora_names, use_dora=config["lora"]["use_dora"],
            )
            if config["merge"]:
                del model, optimizer, parameters
                empty_cache(device)
                merge_dir = staging / ".merged"
                merge_dir.mkdir(parents=True, exist_ok=True)
                try:
                    say("Merging the adapter into a copy of the base model on CPU")
                    merge_dtype = torch.float32 if precision == "fp32" else compute_dtype
                    merged = load_pretrained(
                        transformers.AutoModelForCausalLM, base, local_only, merge_dtype)
                    load_adapter(merged, staging / "adapter")
                    merge_adapter(merged)
                    merged.config.use_cache = True
                    merged.save_pretrained(merge_dir, safe_serialization=True)
                    tokenizer.save_pretrained(merge_dir)
                    for item in merge_dir.iterdir():
                        os.replace(item, staging / item.name)
                    merge_dir.rmdir()
                    metadata["lora"]["merged"] = True
                except Exception as error:  # noqa: BLE001 - a failed merge must keep the adapter
                    merge_error = str(error)[:500] or type(error).__name__
                    metadata["lora"]["merged"] = False
                    say("Warning: could not merge the adapter into a full model "
                        "(not enough CPU memory or an unsupported architecture). "
                        "The adapter itself was saved and is usable.")
                finally:
                    shutil.rmtree(merge_dir, ignore_errors=True)
        else:
            model.config.use_cache = True
            model.save_pretrained(staging, safe_serialization=True)
            tokenizer.save_pretrained(staging)
        if merge_error:
            metadata["merge_error"] = merge_error
        (staging / METADATA_NAME).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        publish(staging, output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if method == "lora":
        say(f"Saved adapter to {output / 'adapter'}")
    if paused:
        say(f"Paused at step {completed}")
    say(f"Saved model to {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mariana.studio.finetune.trainer",
        description="Fine-tune a Hugging Face causal language model from a Studio job file.",
    )
    parser.add_argument("--config", required=True, help="path to the JSON job file")
    arguments = parser.parse_args(argv)
    try:
        return run(load_config(arguments.config))
    except TrainerError as error:
        say(f"ERROR: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
