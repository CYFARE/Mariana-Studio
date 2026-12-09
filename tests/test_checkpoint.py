"""Safe checkpoint loading shared by DRV-LM and NCM."""

from __future__ import annotations

import torch
import pytest

from mariana.checkpoint import load_checkpoint


class UnsafePayload:
    """A harmless stand-in for a pickle global that a checkpoint must never run."""


def test_plain_tensor_and_config_checkpoint_loads(tmp_path):
    path = tmp_path / "safe.pt"
    torch.save({"step": 3, "model": {"w": torch.zeros(2)}, "cfg": {"dim": 8}}, path)
    state = load_checkpoint(path)
    assert state["step"] == 3 and state["cfg"]["dim"] == 8
    assert torch.equal(state["model"]["w"], torch.zeros(2))
    mapped = load_checkpoint(path, mmap=True)
    assert mapped["step"] == 3 and mapped["cfg"]["dim"] == 8
    assert torch.equal(mapped["model"]["w"], torch.zeros(2))


def test_checkpoint_with_a_python_object_is_rejected(tmp_path):
    path = tmp_path / "unsafe.pt"
    torch.save({"payload": UnsafePayload()}, path)
    with pytest.raises(ValueError, match="not a safe Mariana checkpoint"):
        load_checkpoint(path)


def test_checkpoint_that_is_not_a_dictionary_is_rejected(tmp_path):
    path = tmp_path / "list.pt"
    torch.save([1, 2, 3], path)
    with pytest.raises(ValueError, match="expected a dictionary"):
        load_checkpoint(path)


def test_missing_checkpoint_keeps_the_normal_file_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")
