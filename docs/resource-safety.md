# Resource safety: RAM, VRAM and canvas limits

Mariana prefers to stop a run with an actionable message over letting a laptop
thrash swap or a GPU driver stall the desktop. This note lists the guards and
the operator overrides.

## Tests are CPU-only by default

`tests/conftest.py` hides CUDA unless `MARIANA_TEST_CUDA=1` is set. A routine
`python -m pytest` therefore never creates a CUDA context, never loads the
NVIDIA driver into the test process, and never allocates VRAM. The grouped-MoE
parity tests in `tests/test_train.py` skip unless the variable is set:

```bash
MARIANA_TEST_CUDA=1 .venv/bin/python -m pytest tests/test_train.py -q
```

This is also the project rule: tests must not require a GPU, network or a real
model.

## Training preflight

`mariana train` builds the model, then calls `_fit_training_batch` before it
creates the data loaders. The estimate covers gradients, AdamW state, per-layer
activations, the attention score matrix and vocabulary logits. Weights are
excluded because the model is already resident.

- If the requested micro-batch does not fit, the runtime reduces `--batch` and
  raises `--grad-accum` to keep the effective batch close to the request. It
  prints a `Memory:` line with the new values.
- If even batch 1 does not fit, it raises `MemoryPressureError` with the exact
  required and safely available bytes and concrete options.
- `MARIANA_ALLOW_LOW_MEMORY=1` turns the refusal into a warning for an operator
  who wants to try anyway.

`mariana.memory.estimate_training_bytes` is a conservative estimate, not an
allocator. Use it as a guard, not as a benchmark. Host RAM probes read
`/proc/meminfo`; on platforms without it the preflight is skipped rather than
blocked on an unreliable free-page number.

## Local models in Studio

- Studio's Transformers loading checks the model's parameter count against
  free VRAM (or host RAM for CPU placement) before `from_pretrained`; a model
  that cannot fit is rejected with an actionable `ModelError` instead of
  fragmenting the GPU.
- Mariana checkpoint loading checks the checkpoint's parameter count the same
  way.
- `ModelGateway.stream` converts a runtime OOM raised by any backend into a
  `ModelError`, frees the device cache first and includes the original technical
  detail. The request fails; the Studio process and desktop keep running.
- Fine-tuning already auto-tunes VRAM for 6–8 GB cards. It now also checks host
  RAM before loading the base weights, because even a GPU run keeps one full
  host copy during `from_pretrained`.

## Frontend canvas budget

`Studio.canvasScale(width, height, devicePixelRatio)` caps a canvas backing
store at **8,000,000 pixels** and a device-pixel ratio of 2. The CSS size is
unchanged, so the browser scales the smaller bitmap. The 3D agent graph and the
training loss chart both use it; a 4K window at DPR 3 allocates the same budget
as a 1080p window instead of a 24 MP surface.

## Host-level checks

These are outside the repository but make the next freeze diagnosable:

```bash
# Persistent kernel/journal history.  /var/log is a tmpfs on some installs.
# Bind-mount a disk directory over /var/log/journal, then:
#   Storage=persistent  in /etc/systemd/journald.conf
# and keep nmi_watchdog enabled so a hard lockup panics with a trace.

# Run the whole suite under a cgroup and with the GPU hidden.
systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=2G \
  -E CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q

# Capture the next hang (redirect to disk, not /var/log).
stdbuf -oL journalctl -kf > ~/mariana-kernel.log &
vmstat 1 600 > ~/mariana-vmstat.log &
nvidia-smi dmon -s pucm -d 1 > ~/mariana-gpu.log &
```

On the reference 31 GiB / RTX 4060 laptop the heavy CPU subset
(`test_train`, `test_export`, `test_model`, tiny configs) peaked at **936 MB**
RSS with CUDA hidden, so a routine test run is not a realistic RAM-OOM source.
If a freeze recurs, check whether `Ctrl+Alt+F3` or SSH still responds: a live
TTY/SSH points at the compositor or GPU driver rather than a kernel-wide OOM.
