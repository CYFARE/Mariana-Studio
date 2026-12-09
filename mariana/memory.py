"""Resource guards for host RAM and accelerator memory.

The module is pure standard library so the torch-free core can import it.  It
answers three questions before a run starts or after an allocation fails:

* how much host memory is actually usable right now (:func:`snapshot`);
* how large a training step is likely to be (:func:`estimate_training_bytes`);
* whether a failure is an out-of-memory condition and what to do
  (:func:`is_oom_error`, :func:`oom_hint`, :class:`MemoryPressureError`).

Estimates are deliberately conservative and advisory where hardware-specific
details are unknown.  A refusal is always actionable, and
``MARIANA_ALLOW_LOW_MEMORY=1`` lets an operator override it.
"""

from __future__ import annotations

import os

GIB = 1024 ** 3
MIB = 1024 ** 2
DEFAULT_RESERVE = 768 * MIB
WEIGHT_BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0}

# Messages used by PyTorch, CUDA, XPU, MPS, ROCm and the C++ allocator.  They
# are matched case-insensitively after the exception type check.
_OOM_MARKERS = (
    "out of memory",
    "outofmemory",
    "cuda error: out of memory",
    "cublas_status_alloc_failed",
    "cublaslt_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "hip out of memory",
    "mps backend out of memory",
    "xpu out of memory",
    "std::bad_alloc",
    "bad_alloc",
    "cannot allocate memory",
    "not enough memory",
    "failed to allocate",
)


class MemoryPressureError(RuntimeError):
    """A run was stopped before it exhausted RAM or accelerator memory."""

    def __init__(self, message: str, *, required: int = 0, available: int = 0):
        super().__init__(message)
        self.required = int(max(0, required))
        self.available = int(max(0, available))


def describe_bytes(value: int | float) -> str:
    """A short human-readable size, e.g. ``3.4 GB``."""
    size = float(max(0, value))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def _row(total: int, available: int, source: str) -> dict:
    total = max(0, int(total))
    available = max(0, min(total, int(available))) if total else 0
    used = max(0, total - available)
    return {
        "total": total,
        "available": available,
        "used": used,
        "percent": round(used * 100 / total, 1) if total else 0.0,
        "source": source,
    }


def _linux_snapshot() -> dict | None:
    try:
        rows: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                if not value:
                    continue
                try:
                    rows[key] = int(value.strip().split()[0]) * 1024
                except (IndexError, ValueError):
                    continue
    except OSError:
        return None
    total = rows.get("MemTotal", 0)
    if total <= 0:
        return None
    available = rows.get("MemAvailable")
    if available is None:
        available = (rows.get("MemFree", 0) + rows.get("Buffers", 0)
                     + rows.get("Cached", 0))
    return _row(total, available, "/proc/meminfo")


def snapshot() -> dict:
    """Host memory in bytes, with an empty snapshot when it cannot be read.

    Linux reports ``MemAvailable`` (what a new allocation can use without
    swapping).  Other POSIX systems fall back to ``sysconf``; an unknown host
    returns zeros, which every guard treats as "do not block".
    """
    row = _linux_snapshot()
    if row is not None:
        return row
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        total = page * os.sysconf("SC_PHYS_PAGES")
        available = page * os.sysconf("SC_AVPHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return {"total": 0, "available": 0, "used": 0, "percent": 0.0,
                "source": "unknown"}
    return _row(total, available, "sysconf")


def is_oom_error(error) -> bool:
    """Whether an exception represents an out-of-memory condition."""
    if error is None:
        return False
    name = type(error).__name__.lower()
    if name in {"memoryerror", "outofmemoryerror"} or "outofmemory" in name:
        return True
    text = str(error).lower()
    return any(marker in text for marker in _OOM_MARKERS)


def oom_hint(error, context: str = "The run") -> str:
    """An actionable message for an OOM failure, without a traceback."""
    text = str(error or "")
    lowered = text.lower()
    accelerator = any(word in lowered for word in
                      ("cuda", "cublas", "cudnn", "xpu", "hip", "mps", "gpu", "vram"))
    kind = "GPU memory (VRAM)" if accelerator else "memory"
    detail = f"{type(error).__name__}: {text}".strip()
    if len(detail) > 600:
        detail = detail[:600].rstrip() + "…"
    action = ("Close other GPU applications, reduce the batch size or context length, "
              "or use a smaller or quantized model." if accelerator else
              "Close large applications, reduce the batch size, context length or "
              "number of agents, or use a smaller model.")
    return f"{context} ran out of {kind}. {action} Technical detail: {detail}"


def check(required: int, *, what: str, available: int, total: int = 0,
          reserve: int = DEFAULT_RESERVE, suggestions=(),
          override_env: str = "MARIANA_ALLOW_LOW_MEMORY") -> bool:
    """Refuse a reservation that cannot fit with a safety margin.

    Returns ``True`` when the request fits, and ``False`` when it does not but
    ``override_env`` is set.  Raises :class:`MemoryPressureError` otherwise.
    An unknown (zero) availability never blocks, because a wrong probe must not
    prevent a valid run.
    """
    required = max(0, int(required or 0))
    available = max(0, int(available or 0))
    if not required or not available:
        return True
    usable = max(0, available - max(0, int(reserve or 0)))
    if required <= usable:
        return True
    actions = " ".join(str(item) for item in suggestions if item)
    message = (
        f"{what} needs about {describe_bytes(required)}, but only "
        f"{describe_bytes(usable)} is safely available"
        + (f" of {describe_bytes(available)}" if total else "")
        + (f". {actions}" if actions else "")
    )
    if os.environ.get(override_env) == "1":
        return False
    raise MemoryPressureError(message, required=required, available=usable)


def estimate_training_bytes(parameters: int, *, trainable: int = 0, batch: int = 1,
                            ctx: int = 512, layers: int = 1, dim: int = 64,
                            vocab: int = 0, precision: str = "fp32",
                            optimizer: str = "adamw",
                            gradient_checkpointing: bool = False,
                            include_weights: bool = True) -> dict:
    """Estimate the bytes one training run needs for weights and one step.

    ``include_weights`` is false when the model is already resident, so the
    result describes the *incremental* requirement (gradients, optimizer state,
    activations and logits).  ``reserve`` inside the total covers allocator
    slack and temporary buffers.
    """
    parameters = max(0, int(parameters or 0))
    trainable = parameters if trainable <= 0 else max(0, min(parameters, int(trainable)))
    batch = max(1, int(batch or 1))
    ctx = max(1, int(ctx or 1))
    layers = max(1, int(layers or 1))
    dim = max(1, int(dim or 1))
    vocab = max(0, int(vocab or 0))

    weights = int(parameters * WEIGHT_BYTES.get(precision, 4.0)) if include_weights else 0
    gradients = trainable * 4  # fp32 gradients
    optimizer_state = trainable * (8 if optimizer == "adamw" else 4)
    # A conservative per-layer activation term plus one score/probability matrix
    # and the vocabulary logits the forward pass materialises.
    per_layer = 2 if gradient_checkpointing else 10
    activations = batch * ctx * dim * per_layer * layers * 4
    attention = batch * ctx * ctx * 4 * 2
    logits = batch * ctx * vocab * 4
    total = weights + gradients + optimizer_state + activations + attention + logits
    total += DEFAULT_RESERVE
    return {
        "parameters": parameters,
        "trainable": trainable,
        "batch": batch,
        "ctx": ctx,
        "weights": int(weights),
        "gradients": int(gradients),
        "optimizer": int(optimizer_state),
        "activations": int(activations),
        "attention": int(attention),
        "logits": int(logits),
        "reserved": DEFAULT_RESERVE,
        "total": int(total),
    }
