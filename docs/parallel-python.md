# Parallel Python venvs: GIL and nogil

Mariana keeps the standard GIL virtual environment for compatibility and uses a
verified free-threaded CPython environment in `.venv-nogil` by default. The
free-threaded build runs Python bytecode on several threads at once, which is
useful for the pure-Python work behind agent swarms, tool batches, parsing and
report compression. It does not make PyTorch kernels faster: torch already
releases the GIL inside its own operators.

Both environments are ordinary virtual environments. They are git-ignored and
can be rebuilt at any time:

```bash
python mariana.py setup                 # .venv + .venv-nogil, nogil by default
python scripts/venv_matrix.py create --install
                                        # repair/rebuild .venv-nogil only
```

`setup` installs [uv](https://docs.astral.sh/uv/) automatically when it is
missing, asks it to install a `3.14t` interpreter if needed, creates
`.venv-nogil` with pip seeded, and installs the same `requirements-*.txt`
profile in both lanes. The advanced `venv_matrix.py create --install` command
adds pytest/pyflakes unless `--no-dev` is passed. The default profile is `auto`,
which resolves the GPU-first wheel with a CPU fallback, just like the GIL
environment. Use `--no-nogil` for a GIL-only install, `--no-uv` to forbid the
uv download, `--profile cpu` for a deliberately small lane, `--profile cuda|xpu`
to pin a wheel index, and `--extras all` for the optional groups.

### GPU in the free-threaded lane

A CPU-only wheel already satisfies `torch>=2.5`, so a plain reinstall will not
replace it. Check what each lane actually has:

```bash
python scripts/venv_matrix.py status
python mariana.py runtime
```

If the nogil lane reports `torch 2.15.0+cpu (CPU only)`, replace it with the
GPU wheel for that interpreter and verify it with a real kernel:

```bash
python scripts/venv_matrix.py create --install --profile auto --reinstall
PYTHON_GIL=0 .venv-nogil/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print((torch.randn(1024, 1024, device='cuda') @ torch.ones(1024, 1024, device='cuda')).sum().item())"
```

The `--reinstall` flag is required for the CPU-to-GPU switch because pip would
otherwise consider the existing `+cpu` build sufficient. On the reference
machine (RTX 4060 Laptop, CPython 3.14.8 free-threaded, PyTorch 2.15.0+cu132)
the reinstall produced a working CUDA matmul with `sys._is_gil_enabled()`
returning `False`. `python mariana.py studio` then reports
`device.type = cuda`, `device.lane = nogil` and a live GPU memory meter. If a
free-threaded CUDA wheel for the requested PyTorch release is not published,
the installer reports that clearly; use `--gil` for the GPU job or stay on the
CPU in the nogil lane rather than assuming the GPU was selected.

## Selecting the lane

The free-threaded lane is used by default whenever it is installed and verified.
`--gil` (or `MARIANA_NOGIL=0`) forces the GIL environment, while `--nogil` makes
a missing lane explicit instead of falling back silently:

```bash
python mariana.py studio                   # nogil after setup
python mariana.py --gil studio             # force the GIL lane
python mariana.py --nogil studio           # explicit nogil preference
MARIANA_NOGIL=0 python mariana.py studio   # same as --gil
python mariana.py runtime                  # show both interpreters and GIL state
```

The wrapper re-executes itself in `.venv-nogil` before PyTorch is imported. If
the lane is missing, it prints one hint and keeps the GIL interpreter; a command
never fails only because the optional lane was requested. The child receives
`MARIANA_NOGIL_ACTIVE=1` and `PYTHON_GIL=0`, so the choice cannot loop or be
silently re-enabled.

Two other variables are available for custom installs:

- `MARIANA_NOGIL_PYTHON=/path/to/python3.14t` selects a specific free-threaded
  interpreter.
- `MARIANA_NOGIL_VENV=/path/to/venv` changes the lane directory.

## Matrix commands

```bash
python scripts/venv_matrix.py status            # versions, GIL state, marker
python scripts/venv_matrix.py test              # safe subset in nogil
python scripts/venv_matrix.py test --both       # GIL + nogil, in parallel
python scripts/venv_matrix.py test --full       # complete suite (needs --extras all)
python scripts/venv_matrix.py bench             # threaded workload in both lanes
python scripts/venv_matrix.py run -- scripts/parallel_bench.py
```

The marker `.venv-nogil/.mariana-nogil.json` records the interpreter version,
profile, extras, pip presence and creation time. It also carries `"ready"`:
setup writes `false` when a lane's interpreter, pip or wheel install is
incomplete, and the wrapper will not select that lane until a later setup or
`venv_matrix.py create --install` repairs it. The lane is otherwise verified by
probing the interpreter for `Py_GIL_DISABLED=1` and `sys._is_gil_enabled() ==
False` before a benchmark or install is trusted.

## Studio's lane-aware worker layer

Studio does not guess which parallelism to use. `mariana/parallel.py` exposes
one ordered mapper, `map_ordered(function, items)`, and every call site states
whether its work is CPU-bound:

| Work | GIL lane | nogil lane |
| --- | --- | --- |
| Corpus file probing and extraction | process pool (large folders) | thread pool |
| File reads and other I/O | threads | threads |
| Diagnostics, search, chat turns | unchanged sequential / existing pools | unchanged |

Small batches stay serial, because starting a pool would cost more than the
work itself. Corpus inspection only starts a process pool above 2,000 files and
a thread pool above 128 files; extraction batches at 64 files and uses threads
on the nogil lane only. Results are merged in input order, so corpus documents,
skip reports and fingerprints are byte-for-byte identical to a serial run.

`MARIANA_PARALLEL` overrides the choice for a benchmark or a constrained host:

```bash
MARIANA_PARALLEL=off python mariana.py studio       # serial, minimum memory
MARIANA_PARALLEL=threads python mariana.py studio   # force the thread pool
MARIANA_PARALLEL=processes python mariana.py studio # force the process pool
```

When the parent has no importable `__main__` path (a stdin REPL, `python -c`,
a frozen app), the process lane falls back to threads instead of failing.

### Measured Studio results

These numbers compare the same input before and after the change on the
reference machine (32 logical CPUs, CPython 3.14, local SSD):

| Operation | Before | After | Change |
| --- | ---: | ---: | ---: |
| Small JSON API request, keep-alive loopback | 42.0 ms | 0.23 ms | ~180× |
| Route resolution, 150 registered routes | 20–25 µs | 3.5–4.8 µs | ~5× |
| Inspect 3,000 tiny corpus files, nogil lane | 268 ms | 71 ms | 3.8× |
| Inspect 3,000 tiny corpus files, GIL lane | 299 ms | 183 ms | 1.6× |
| Extract 400 text files, nogil lane | 210 ms | 62 ms | 3.4× |
| Estimate 1 MB of ASCII context tokens | 28.8 ms | 0.19 µs | ~150,000× |
| Warm `/` static page request | 0.34 ms | 0.25 ms | 1.4× |
| Warm `/api/models` request | 0.39 ms | 0.31 ms | 1.2× |
| Re-check 200 unchanged diagnostics files | 340 ms | 12 ms | 28× |
| List 300 agents plus 1,000 runs | 36.4 ms | 12.7 ms | 2.9× |
| Re-open a cached 27 KB Python outline | 5.5 ms | 30–80 µs | 70–180× |
| Local decode, 96 tokens after a 64-token prefill, CUDA | 0.601 s | 0.225 s | 2.67× |

The 42 ms request was not service time: unbuffered header writes plus Nagle
and delayed ACK on a keep-alive loopback socket. The transport now sets
`TCP_NODELAY`, buffers status/headers/body, and accepts a deeper connection
backlog. The route trie keeps the old literal-beats-parameter rule and
registration-order tie-break. Token estimates use the interpreter's cached
ASCII flag and count mixed text with `encode("ascii", "ignore")` instead of a
Python loop per character.

Local generation now runs under `torch.inference_mode()`, reuses the 1×1 decode
token and mask tensors, and applies the CUDA TF32/fused-SDPA policy through
`device.configure_inference`. These remove autograd bookkeeping and dispatch
overhead; they are not a claim about kernels measured on every GPU.

Cached decoding uses a growable, preallocated KV cache (`grow_cache=True` on
prefill). The cache doubles when needed and writes only the new rows, instead
of concatenating the whole prefix on every token; speculative rejection moves
the logical end back without copying. The reference RTX 4060 measured 0.225 s
instead of 0.601 s for 96 decode steps after a 64-token prefill (**2.67×**).
CPU decode was unchanged (0.83 s either way) because the small model is
compute-bound there. The ordinary list cache remains the default for callers
that pass `return_kv` without opting in, so exports, training and third-party
code see the same type as before.

## Measured result

`scripts/parallel_bench.py` parses a tool-call reply, validates an AML document
and compresses a report 6,000 times serially and then across 8 threads. On an
Intel Core i9-14900HX (32 logical CPUs, Linux, CPython 3.14.10 GIL versus
CPython 3.14.8 free-threaded, both with torch 2.15 CPU and NumPy 2.5; this CPU
benchmark predates the CUDA reinstall of the nogil lane):

| Lane | Serial | 8 threads | Speedup |
| --- | ---: | ---: | ---: |
| GIL | 5.7 s | 8.7 s | 0.65× |
| nogil | 6.1 s | 0.8 s | 7.60× |

The nogil lane therefore delivered about **10.9× the threaded throughput** of
the GIL lane for this workload, at the cost of a slightly slower single-thread
run (6.1 s versus 5.7 s). The exact numbers depend on the CPU, scheduler and
workload. Run the command on the target machine before choosing a lane; a
speedup below about 1.1× means the workload is I/O-bound or too small to
amortise thread startup.

## What is safe in the nogil lane

The complete CPU suite passes in `.venv-nogil` with free-threaded torch, NumPy,
Transformers, safetensors, pyarrow, gguf and onnxruntime wheels; install them
with `create --install --extras all` before `test --full`. The safe subset used by
`venv_matrix.py test` covers agent schema/tool calls/missions/tools,
conversation storage, Chat Solo/Swarm and the IDE service without optional GPU
or network dependencies.

Guardrails:

- Keep both environments installed. Free-threaded CUDA/XPU builds are available
  for current PyTorch releases, but `bitsandbytes`, vendor runtimes and some
  optional packages may lag behind; use `--gil` for a command that needs one of
  them and `--reinstall` when switching an existing lane from CPU to GPU.
- A free-threaded build can still be started with `PYTHON_GIL=1`; the matrix
  rejects that state. To check by hand:
  `python -c "import sys,sysconfig; print(sysconfig.get_config_var('Py_GIL_DISABLED'), sys._is_gil_enabled())"`
- Do not share mutable Python objects across threads expecting torn-free reads;
  free-threaded CPython removes the GIL but not data races. Mariana's per-manager
  locks, immutable event dicts and bounded queues remain required.
- C extensions must be built for the free-threaded ABI. `uv pip install` resolves
  compatible wheels; a source build may fall back to the GIL ABI and refuse to
  import.
- Training and inference spend most of their time in torch kernels, which release
  the GIL themselves, so the nogil lane's advantage is concentrated in the Python
  work around them (tool batches, parsing, agent swarms, report compression).
  Benchmark the target machine before choosing a lane for a GPU job; a CUDA wheel
  in `.venv-nogil` is now a supported configuration, not a reason to force GIL.

## Validation record

The lane was validated with the full suite in both environments, a live Studio
boot, and a CUDA kernel in the free-threaded interpreter:

```bash
.venv/bin/python -m pytest -q
.venv-nogil/bin/python -m pytest -q
python mariana.py studio --no-browser          # default, verified lane
python mariana.py --nogil studio --no-browser   # explicit nogil preference
python scripts/venv_matrix.py status
PYTHON_GIL=0 .venv-nogil/bin/python -c "import torch; print(torch.cuda.is_available())"
```

Optional dependencies that are absent in one lane are reported as skipped by
pytest; they are not required for the safe subset.
