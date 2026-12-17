"""Eager optimizer construction: behaviour parity and no Dynamo import."""

from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from mariana.optim import adamw


def test_adamw_steps_and_round_trips_state():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = adamw([parameter], lr=0.1, weight_decay=0.0)
    before = parameter.detach().clone()
    optimizer.zero_grad()
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert not torch.equal(parameter.detach(), before)
    assert torch.isfinite(parameter).all()

    state = optimizer.state_dict()
    restored = adamw([parameter], lr=0.1, weight_decay=0.0)
    restored.load_state_dict(state)
    assert restored.state_dict()["param_groups"][0]["lr"] == pytest.approx(0.1)
    assert len(restored.state[parameter]["exp_avg"]) == 2


def test_adamw_honours_methods_patched_on_the_torch_class():
    parameter = torch.nn.Parameter(torch.ones(1))
    with patch("torch.optim.AdamW.load_state_dict") as load:
        optimizer = adamw([parameter], lr=0.1)
        optimizer.load_state_dict(optimizer.state_dict())
    load.assert_called_once()


def test_adamw_falls_back_when_fused_is_unavailable():
    parameter = torch.nn.Parameter(torch.ones(1))
    sentinel = object()
    calls = []

    def factory(params, **kwargs):
        calls.append(kwargs)
        if kwargs.get("fused"):
            raise TypeError("fused unsupported")
        return sentinel

    with patch("torch.optim.AdamW", side_effect=factory):
        optimizer = adamw([parameter], lr=0.1, fused=True)
    assert optimizer is sentinel
    assert calls == [{"lr": 0.1, "fused": True}, {"lr": 0.1}]


def test_adamw_does_not_import_dynamo_in_a_fresh_process():
    script = """
import json, sys, torch
from mariana.optim import adamw
parameter = torch.nn.Parameter(torch.ones(2))
optimizer = adamw([parameter], lr=0.1)
optimizer.zero_grad()
parameter.grad = torch.ones_like(parameter)
optimizer.step()
optimizer.load_state_dict(optimizer.state_dict())
print(json.dumps({
    "dynamo": "torch._dynamo" in sys.modules,
    "inductor": "torch._inductor" in sys.modules,
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"dynamo": False, "inductor": False}
