"""Checkpoint I/O shared by DRV-LM and NCM.

Mariana checkpoints are dictionaries of tensors, JSON-compatible config values
and optimizer state.  Loading a ``.pt`` file with ``weights_only=False`` lets a
hostile pickle execute arbitrary code, so the shared loader only accepts the
safe subset and turns a rejected object into an actionable error.  Training
writers still save through their own atomic writers; this module owns the read
side where untrusted input enters the process.
"""

from __future__ import annotations

import pickle

import torch


def load_checkpoint(path, map_location="cpu", mmap: bool = False):
    """Load a Mariana checkpoint without executing arbitrary pickle payloads.

    ``weights_only=True`` accepts tensors and plain Python containers (the shape
    every Mariana checkpoint uses).  A file containing another global object is
    rejected with the same message the CLI can show to the operator.  Missing
    files and ordinary I/O errors propagate unchanged.

    ``mmap=True`` memory-maps CPU tensors on torch versions and checkpoint
    formats that support it, so inspecting a large checkpoint does not copy it
    into the heap.  Legacy files transparently take the ordinary path.
    """
    def load(use_mmap: bool):
        options = {"map_location": map_location, "weights_only": True}
        if use_mmap:
            options["mmap"] = True
        return torch.load(path, **options)

    cpu_target = (map_location == "cpu"
                  or getattr(map_location, "type", None) == "cpu")
    try:
        if mmap and cpu_target:
            try:
                state = load(True)
            except (TypeError, RuntimeError, ValueError):
                state = load(False)
        else:
            state = load(False)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(
            f"{path} is not a safe Mariana checkpoint: {error}. "
            "Mariana checkpoints contain tensors and plain config data only; "
            "do not load a .pt file from an untrusted source."
        ) from error
    if not isinstance(state, dict):
        raise ValueError(
            f"{path} is not a Mariana checkpoint: expected a dictionary, "
            f"found {type(state).__name__}. Restore it from backups/ or train a new model."
        )
    return state


__all__ = ["load_checkpoint"]
