"""The Hugging Face fine-tune trainer, run as the real subprocess Studio launches."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from mariana.studio.finetune.trainer import (
    TrainerError,
    base_parameter_count,
    compute_loss,
    load_config,
    microbatch_sum,
    model_context_limit,
    normalise_accumulated_grads,
    prepare_output,
    rebuild_for_context_limit,
)
from tests.helpers import ROOT, make_tiny_transformer

pytest.importorskip("transformers")

STEP_LINE = re.compile(r"^step (\d+)/(\d+) \| total \d+\.\d{4} \| lr \d\.\d{2}e[-+]\d{2} \| tok/s \d+$")
VAL_LINE = re.compile(r"^VAL step \d+: total \d+\.\d{4} \| ppl \d+\.\d{2}$")
PARAMETERS_LINE = re.compile(
    r"^Parameters: (\d+\.\d{2})M total \| (\d+\.\d{2})M trainable \((\d+\.\d{2})%\)$"
)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return make_tiny_transformer(tmp_path_factory.mktemp("base") / "tiny-gpt2")


@pytest.fixture()
def corpus(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("The quick brown fox jumps over the lazy dog. " * 120, encoding="utf-8")
    return path


def run_trainer(tmp_path, **config):
    job = tmp_path / "job.json"
    settings = {"steps": 3, "batch": 2, "block_size": 32, "eval_every": 2, "device": "cpu",
                "warmup": 1, **config}
    job.write_text(json.dumps(settings), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-m", "mariana.studio.finetune.trainer", "--config", str(job)],
        cwd=ROOT, capture_output=True, text=True, timeout=240,
    )
    return completed, completed.stdout.splitlines()


def logits(folder, tokens):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(folder).eval()
    with torch.no_grad():
        return model(tokens).logits


def test_lora_run_reports_progress_and_writes_adapter_and_merged_model(tmp_path, base, corpus):
    output = tmp_path / "models" / "tuned"
    completed, lines = run_trainer(
        tmp_path, base=str(base), output=str(output), data={"corpus": str(corpus)},
        method="lora", lr=0.05, lora={"r": 4, "alpha": 8, "dropout": 0.0},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    steps = [line for line in lines if STEP_LINE.match(line)]
    assert [STEP_LINE.match(line).group(1) for line in steps] == ["1", "2", "3"]
    assert sum(bool(VAL_LINE.match(line)) for line in lines) == 2  # step 2 and the final step
    parameters = next(PARAMETERS_LINE.match(line) for line in lines if PARAMETERS_LINE.match(line))
    assert 0 < float(parameters.group(3)) < 50
    assert lines[-1] == f"Saved model to {output}"
    for name in ("config.json", "model.safetensors", "tokenizer.json", "mariana-finetune.json",
                 "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
        assert (output / name).is_file(), name
    metadata = json.loads((output / "mariana-finetune.json").read_text())
    assert metadata["method"] == "lora" and metadata["steps_completed"] == 3
    assert metadata["paused"] is False and metadata["data"]["text_blocks"] > 0
    assert metadata["lora"]["r"] == 4 and metadata["lora"]["target_modules"] > 0
    assert metadata["val_loss"] is not None and metadata["base"] == str(base)

    from transformers import AutoModelForCausalLM

    from mariana.studio.finetune.lora import load_adapter

    tokens = torch.randint(0, 200, (1, 12))
    merged = logits(output, tokens)
    assert not torch.allclose(merged, logits(base, tokens), atol=1e-4)  # training changed it
    adapted = AutoModelForCausalLM.from_pretrained(base).eval()
    load_adapter(adapted, output / "adapter")
    with torch.no_grad():
        assert torch.allclose(adapted(tokens).logits, merged, atol=1e-4)
    assert not list(output.parent.glob(".tuned.*"))  # no staging folder is left behind


def test_chunked_loss_matches_one_shot_cross_entropy(base):
    from transformers import AutoModelForCausalLM

    from mariana.studio.finetune import trainer

    model = AutoModelForCausalLM.from_pretrained(base).eval()
    assert trainer._chunked_head(model) is not None  # the fast path is exercised below
    torch.manual_seed(0)
    input_ids = torch.randint(0, 300, (2, 16))
    labels = input_ids.clone()
    labels[0, :4] = -100
    attention = torch.ones_like(input_ids)
    loss, supervised = compute_loss(
        model, {"input_ids": input_ids, "attention_mask": attention, "labels": labels},
        False, torch.device("cpu"), torch.float32, 5)
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention).logits[:, :-1].float()
    expected = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
        ignore_index=-100, reduction="sum") / supervised
    assert supervised == int((labels[:, 1:] != -100).sum())
    assert torch.allclose(loss, expected, atol=1e-4)

    # A logit transform means the backbone+head fast path is not exact.
    model.config.final_logit_softcapping = 30.0
    assert trainer._chunked_head(model) is None


def test_fp16_quantized_compute_enables_gradient_scaling():
    from mariana.studio.finetune.trainer import amp_needs_scaling

    assert amp_needs_scaling("fp32", "4bit", torch.float16)
    assert not amp_needs_scaling("fp32", "4bit", torch.bfloat16)
    assert amp_needs_scaling("fp16", "none", torch.float16)
    assert not amp_needs_scaling("bf16", "none", torch.bfloat16)
    assert not amp_needs_scaling("fp32", "none", torch.float32)


def test_quantized_load_uses_the_compute_dtype():
    from mariana.studio.finetune.trainer import load_pretrained

    captured = {}

    class Loader:
        @staticmethod
        def from_pretrained(base, **kwargs):
            captured.update(kwargs)
            return object()

    load_pretrained(Loader, "base", True, None, quantization="4bit",
                    compute_dtype=torch.bfloat16, device=torch.device("cpu"))
    assert captured["dtype"] == torch.bfloat16
    assert captured["quantization_config"].load_in_4bit is True


def test_oom_guidance_matches_the_active_quantization():
    from mariana.studio.finetune import trainer

    plain = str(trainer._oom_error())
    assert "4-bit quantization (QLoRA)" in plain
    eight = str(trainer._oom_error("8bit"))
    assert "4-bit quantization instead of 8-bit" in eight
    dora = str(trainer._oom_error("4bit", dora=True))
    assert "4-bit quantization" not in dora
    assert "plain LoRA instead of DoRA" in dora


def test_job_config_accepts_low_vram_settings(tmp_path):
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "base": "b", "output": "o", "quantization": "4bit", "auto_memory": False,
        "chunked_logits": False, "max_tokens": 123_456, "parameters": 7_000_000_000,
        "lora": {"use_dora": True},
    }), encoding="utf-8")
    config = load_config(str(job))
    assert config["quantization"] == "4bit" and config["auto_memory"] is False
    assert config["chunked_logits"] is False
    assert config["lora"]["use_dora"] is True
    assert config["max_tokens"] == 123_456 and config["parameters"] == 7_000_000_000

    job.write_text(json.dumps({"base": "b", "output": "o", "quantization": "3bit"}), encoding="utf-8")
    with pytest.raises(TrainerError, match="quantization"):
        load_config(str(job))
    job.write_text(json.dumps({"base": "b", "output": "o", "method": "full",
                               "quantization": "8bit"}), encoding="utf-8")
    with pytest.raises(TrainerError, match="LoRA"):
        load_config(str(job))


def test_job_config_rejects_invalid_training_bounds(tmp_path):
    job = tmp_path / "job.json"
    base = {"base": "b", "output": "o"}
    cases = [
        ({"method": "full", "lora": {"use_dora": True}}, "DoRA needs the LoRA method"),
        ({"eval_every": 0}, "eval_every"),
        ({"eval_batches": 0}, "eval_batches"),
        ({"warmup": -1}, "warmup"),
        ({"log_every": -1}, "log_every"),
        ({"trainable_layers": 0}, "trainable_layers"),
        ({"lora": {"r": 0}}, "rank"),
        ({"lora": {"alpha": 0}}, "alpha"),
        ({"lora": {"dropout": 1.5}}, "dropout"),
        ({"lora": "flat"}, "lora must be"),
        ({"data": "flat"}, "data must be"),
        ({"data": {"chat_files": "file"}}, "chat_files must be a list"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"lr": "nan"}, "lr"),
        ({"lr": "inf"}, "lr"),
        ({"lora": {"alpha": "nan"}}, "alpha"),
        ({"lora": {"dropout": "nan"}}, "dropout"),
    ]
    for extra, message in cases:
        job.write_text(json.dumps({**base, **extra}), encoding="utf-8")
        with pytest.raises(TrainerError, match=message):
            load_config(str(job))


def test_base_parameter_count_reads_safetensors_headers(base):
    assert base_parameter_count(str(base)) > 0


def test_gradient_accumulation_is_token_weighted():
    losses = [(2.0, 3), (4.0, 1)]
    total = sum(float(microbatch_sum(torch.tensor(loss), count)) for loss, count in losses)
    supervised = sum(count for _, count in losses)
    assert total / supervised == 2.5  # (2*3 + 4*1) / 4, not (2 + 4) / 2

    first = torch.nn.Parameter(torch.zeros(()))
    second = torch.nn.Parameter(torch.zeros(()))
    first.grad = torch.tensor(1.0)
    second.grad = torch.tensor(3.0)
    normalise_accumulated_grads([first, second], supervised, scale=8.0)
    assert first.grad.item() == 2.0
    assert second.grad.item() == 6.0


def test_context_limit_rebuilds_prebuilt_examples(monkeypatch):
    from mariana.studio.finetune import trainer

    config = {"block_size": 64, "seed": 7}
    built = []

    def fake_build(_tokenizer, values):
        built.append(values["block_size"])
        return ["example"], {"tokens": 1}

    monkeypatch.setattr(trainer, "build_examples", fake_build)
    monkeypatch.setattr(
        trainer, "split_examples", lambda examples, seed: (["train"], ["validation"])
    )
    rebuilt = rebuild_for_context_limit(config, object(), 16)
    assert built == [16] and config["block_size"] == 16
    assert rebuilt == ({"tokens": 1}, ["train"], ["validation"])
    assert rebuild_for_context_limit(config, object(), 32) is None


def test_validation_oom_retry_covers_each_example_once(monkeypatch):
    from mariana.studio.finetune import trainer

    examples = list(range(24))
    config = {"batch": 4, "eval_batches": 10, "loss_chunk": 256}
    evaluated = []
    calls = {"count": 0}

    def fake_collate(chunk, _pad_id):
        indices = torch.tensor([chunk], dtype=torch.long)
        return {
            "input_ids": indices,
            "attention_mask": torch.ones_like(indices),
            "labels": torch.ones_like(indices),
        }

    def fake_loss(_model, batch, *_args, **_kwargs):
        calls["count"] += 1
        if calls["count"] == 3:
            raise torch.cuda.OutOfMemoryError("synthetic")
        evaluated.extend(batch["input_ids"].flatten().tolist())
        return torch.tensor(1.0), 1

    monkeypatch.setattr(trainer, "collate", fake_collate)
    monkeypatch.setattr(trainer, "compute_loss", fake_loss)
    monkeypatch.setattr(trainer.torch.cuda, "empty_cache", lambda: None)
    value = trainer.evaluate(
        torch.nn.Linear(1, 1), examples, config, 0, False, torch.device("cpu")
    )
    assert value == 1.0
    assert sorted(evaluated) == list(range(24))


def test_model_context_limit_handles_malformed_configs(tmp_path):
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"max_position_embeddings": "auto"}), encoding="utf-8",
    )
    assert model_context_limit(str(folder)) == 0
    (folder / "config.json").write_text("not json", encoding="utf-8")
    assert model_context_limit(str(folder)) == 0


def test_prepare_output_cleans_stale_staging_folders(tmp_path):
    output = tmp_path / "models" / "tuned"
    stale = output.parent / ".tuned.999.tmp"
    stale.mkdir(parents=True)
    staging = prepare_output(output)
    assert staging.is_dir() and not stale.exists()
    staging.rmdir()


def test_dora_run_writes_a_peft_compatible_adapter(tmp_path, base, corpus):
    from transformers import AutoModelForCausalLM

    from mariana.studio.finetune.lora import load_adapter

    output = tmp_path / "models" / "dora"
    completed, lines = run_trainer(
        tmp_path, base=str(base), output=str(output),
        data={"corpus": str(corpus)}, method="lora", lr=0.05, merge=False,
        lora={"r": 4, "alpha": 8, "dropout": 0.0, "use_dora": True},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    config = json.loads((output / "adapter" / "adapter_config.json").read_text())
    assert config["use_dora"] is True
    from safetensors.torch import load_file

    state = load_file(str(output / "adapter" / "adapter_model.safetensors"))
    assert any(key.endswith(".lora_magnitude_vector.default.weight") for key in state)
    metadata = json.loads((output / "mariana-finetune.json").read_text())
    assert metadata["lora"]["use_dora"] is True
    fresh = AutoModelForCausalLM.from_pretrained(base).eval()
    names = load_adapter(fresh, output / "adapter")
    assert names
    tokens = torch.randint(0, 200, (1, 8))
    with torch.no_grad():
        assert torch.isfinite(fresh(tokens).logits).all()


def test_full_and_last_layer_methods(tmp_path, base, corpus):
    full = tmp_path / "full"
    completed, lines = run_trainer(
        tmp_path, base=str(base), output=str(full), data={"corpus": str(corpus)},
        method="full", steps=2, lr=0.001,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert any(PARAMETERS_LINE.match(line).group(3) == "100.00" for line in lines
               if PARAMETERS_LINE.match(line))
    assert (full / "model.safetensors").is_file() and not (full / "adapter").exists()

    partial = tmp_path / "partial"
    completed, lines = run_trainer(
        tmp_path, base=str(base), output=str(partial), data={"corpus": str(corpus)},
        method="last_layers", trainable_layers=1, steps=2, lr=0.001,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    share = float(next(PARAMETERS_LINE.match(line) for line in lines
                       if PARAMETERS_LINE.match(line)).group(3))
    assert 0 < share < 100
    assert "Training the last 1 transformer block(s)" in lines
    assert json.loads((partial / "mariana-finetune.json").read_text())["method"] == "last_layers"


def test_chat_data_and_pause(tmp_path, base):
    chat = tmp_path / "chat.jsonl"
    rows = [{"messages": [{"role": "user", "content": f"Say {word}"},
                          {"role": "assistant", "content": f"{word}!"}]}
            for word in ("fox", "dog", "quick", "lazy", "brown", "jumps")]
    chat.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    pause = tmp_path / "pause"
    pause.write_text("pause\n")
    output = tmp_path / "chat-tuned"
    completed, lines = run_trainer(
        tmp_path, base=str(base), output=str(output), data={"chat_files": [str(chat)]},
        method="lora", steps=50, merge=False, pause_file=str(pause),
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert any(line.startswith("Data: 6 examples") and "6 chat | 0 text blocks" in line for line in lines)
    assert "Paused at step 1" in lines and lines[-1] == f"Saved model to {output}"
    metadata = json.loads((output / "mariana-finetune.json").read_text())
    assert metadata["paused"] is True and metadata["steps_completed"] == 1
    assert metadata["data"]["chat_examples"] == 6
    assert (output / "adapter" / "adapter_model.safetensors").is_file()
    assert not (output / "model.safetensors").exists()  # merge was turned off


def test_expected_failures_print_one_actionable_error(tmp_path, base, corpus):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    completed, lines = run_trainer(
        tmp_path, base=str(base), output=str(tmp_path / "out"), data={"corpus": str(empty)},
    )
    assert completed.returncode == 1
    assert lines[-1].startswith("ERROR: No training examples were found")
    assert "Traceback" not in completed.stdout + completed.stderr

    completed, lines = run_trainer(
        tmp_path, base=str(base), output=str(base / "inside"), data={"corpus": str(corpus)},
    )
    assert completed.returncode == 1 and "inside it" in lines[-1]

    completed, lines = run_trainer(
        tmp_path, base=str(tmp_path / "no-such-model"), output=str(tmp_path / "out"),
        data={"corpus": str(corpus)},
    )
    assert completed.returncode == 1 and lines[-1].startswith("ERROR: Cannot load")

    completed, lines = run_trainer(
        tmp_path, base=str(base), output=str(tmp_path / "out"), data={"corpus": str(corpus)},
        method="lora", lora={"targets": ["no_such_layer"]},
    )
    assert completed.returncode == 1 and "No layer matches" in lines[-1]
    assert not (tmp_path / "out").exists()
