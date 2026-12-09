"""Cross-platform device & mixed-precision selection.

Preference order for ``--device auto``: CUDA -> Intel XPU -> Apple MPS -> CPU.
Any explicitly requested device that is unavailable falls back to CPU with a
warning, so the same command line works on every machine.
"""

from __future__ import annotations

import contextlib

import torch

from .runtime import free_threaded, gil_enabled


def lane_label() -> str:
    """The interpreter lane running this process, for device diagnostics."""
    if not free_threaded():
        return "GIL"
    return "nogil" if not gil_enabled() else "free-threaded (GIL on)"


def install_hint(requested: str) -> str:
    """The exact command that installs a matching torch build in this lane."""
    profile = requested if requested in {"cuda", "xpu"} else "auto"
    target = requested.upper() if requested in {"cuda", "xpu", "mps"} else "GPU"
    if free_threaded():
        return (f"install a {target}-enabled PyTorch build in this lane with "
                f"`python scripts/venv_matrix.py create --install --profile {profile} "
                f"--reinstall`")
    return (f"install a {target}-enabled PyTorch build with "
            f"`python mariana.py setup --device {profile}`")


def _available(name: str) -> bool:
    """Whether an explicit device string names an available device.

    Accepts an optional ordinal (``cuda:1``), so a multi-GPU request uses the
    device it names instead of falling back to CPU.
    """
    try:
        device = torch.device(name)
    except (RuntimeError, ValueError):
        return False
    try:
        if device.type == "cuda":
            if not torch.cuda.is_available():
                return False
            index = device.index
            return index is None or 0 <= index < torch.cuda.device_count()
        if device.type == "xpu":
            if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
                return False
            index = device.index
            if index is None:
                return True
            try:
                return 0 <= index < torch.xpu.device_count()
            except AttributeError:
                return False
        if device.type == "mps":
            return (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
                and torch.backends.mps.is_built()
            )
        if device.type == "cpu":
            return True
    except Exception:
        return False
    return False


def pick_device(requested: str = "auto") -> torch.device:
    """Resolve a device string to an available torch.device (GPU first).

    An explicit device that this interpreter cannot use warns with the lane,
    the torch build and the command that installs a matching wheel before it
    falls back to CPU.  A CPU-only free-threaded lane is the common cause of a
    silent fallback after switching lanes.
    """
    if requested != "auto":
        if _available(requested):
            return torch.device(requested)
        print(f"[device] requested '{requested}' is unavailable in the "
              f"{lane_label()} lane (torch {torch.__version__}); "
              f"{install_hint(requested)}; falling back to CPU")
        return torch.device("cpu")
    for name in ("cuda", "xpu", "mps", "cpu"):
        if _available(name):
            return torch.device(name)
    return torch.device("cpu")  # pragma: no cover


def bf16_supported(device: torch.device) -> bool:
    if device.type == "cuda":
        return torch.cuda.is_bf16_supported()
    if device.type == "xpu":
        # XPU supports bf16 on Arc/Data-Centre GPUs
        return True
    if device.type == "mps":
        return True  # autocast bf16 is supported on Apple silicon
    if device.type == "cpu":
        try:
            return bool(torch.cpu.is_bf16_supported())
        except Exception:
            return False
    return False


def configure_training(device: torch.device) -> bool:
    """Enable the fastest supported math paths for a training device.

    On CUDA this turns on TF32 for fp32 matmuls/eager cuDNN work, asks for the
    high-precision fp32 matmul policy, and makes sure the fused SDPA backends
    are eligible.  AMP already runs the dense training matmuls in bf16; the
    TF32 policy matters for the remaining fp32 ops and for runs that do not
    use AMP.  It is a no-op elsewhere, so it is safe to call unconditionally.

    Returns ``True`` when CUDA settings were applied.
    """
    if device.type != "cuda":
        return False
    _configure_cuda_math()
    return True


def configure_inference(device: torch.device) -> bool:
    """Apply the same fused/TF32 policy to generation.

    Decoding spends its time in the same projection and attention kernels as
    training.  The flags are idempotent and cheap; calling them per generation
    also repairs a process whose policy was changed by another library.
    """
    if device.type != "cuda":
        return False
    _configure_cuda_math()
    return True


def _configure_cuda_math() -> None:
    """Shared CUDA math policy for training and inference."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    # These are the defaults, but an environment or earlier code may have
    # disabled them; both training and decoding want the fused kernels.
    for name in ("enable_flash_sdp", "enable_mem_efficient_sdp"):
        enable = getattr(torch.backends.cuda, name, None)
        if enable is not None:
            enable(True)


class Amp:
    """Uniform autocast + GradScaler handling across devices.

    dtype resolution:
      * CUDA/XPU: bf16 when supported, else fp16 (with GradScaler)
      * MPS:      bf16 autocast (no scaler; unsupported on MPS)
      * CPU:      fp32 by default (bf16 if ``force`` and supported)
    """

    def __init__(self, device: torch.device, force: bool = False):
        self.device = device
        if device.type in ("cuda", "xpu"):
            if bf16_supported(device):
                self.dtype = torch.bfloat16
            else:
                self.dtype = torch.float16
        elif device.type == "mps":
            self.dtype = torch.bfloat16
        else:  # cpu
            self.dtype = torch.bfloat16 if (force and bf16_supported(device)) else torch.float32

        self.enabled = self.dtype != torch.float32
        self.use_scaler = self.dtype == torch.float16 and device.type in ("cuda", "xpu")
        self.scaler = torch.GradScaler(device.type) if self.use_scaler else None

    def autocast(self):
        if not self.enabled:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    def scale_backward(self, loss: torch.Tensor) -> None:
        if self.use_scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        if self.use_scaler:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()

    def state_dict(self) -> dict:
        return self.scaler.state_dict() if self.use_scaler else {}

    def load_state_dict(self, sd: dict) -> None:
        if self.use_scaler and sd:
            self.scaler.load_state_dict(sd)


def vram_snapshot(device: torch.device) -> dict | None:
    """Free and total accelerator memory in bytes, or ``None`` when unknown."""
    try:
        device = torch.device(device) if not isinstance(device, torch.device) else device
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
        elif device.type == "xpu" and hasattr(torch, "xpu") \
                and hasattr(torch.xpu, "mem_get_info"):
            free, total = torch.xpu.mem_get_info(device)
        else:
            return None
    except Exception:  # noqa: BLE001 - a probe must never fail the run
        return None
    free = max(0, int(free))
    total = max(free, int(total))
    return {"free": free, "total": total, "used": total - free,
            "source": device.type}


def empty_cache(device: torch.device) -> None:
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "xpu" and hasattr(torch, "xpu"):
            torch.xpu.empty_cache()
        elif device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    except Exception:
        pass


def describe(device: torch.device) -> str:
    parts = [f"Device: {device}", f"Threads: {torch.get_num_threads()}",
             f"Lane: {lane_label()}"]
    try:
        if device.type == "cuda":
            p = torch.cuda.get_device_properties(device)
            parts.append(f"GPU: {p.name} ({p.total_memory / 1024**3:.1f} GiB)")
        elif device.type == "xpu" and hasattr(torch, "xpu"):
            p = torch.xpu.get_device_properties(device)
            parts.append(f"GPU: {p.name} ({p.total_memory / 1024**3:.1f} GiB)")
        elif device.type == "cpu":
            available = next((name for name in ("cuda", "xpu", "mps")
                              if _available(name)), "")
            if available:
                parts.append(f"GPU: {available} available but not selected")
            else:
                parts.append(f"GPU: unavailable (torch {torch.__version__}); "
                             f"{install_hint('auto')}")
    except Exception:
        pass
    return "  ".join(parts)
