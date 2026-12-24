# Mariana documentation

This directory holds the design notes, runbooks, and whitepapers for Mariana.
Start with the [main README](../README.md) for install, quick start, and the
Studio workspace overview.

## Whitepapers

See [`whitepapers/`](whitepapers/) for the index and citation details.

| Paper | Topic |
| --- | --- |
| [Sprint-DRV](whitepapers/sprint-drv.md) | Single-pass training for the hybrid diffusion-AR model, including the legacy two-pass baseline and measurements. |
| [CF-LoopT](whitepapers/cf-loopt.md) | Cross-frequency fast/slow loop state, depth FiLM and input injection, curriculum depth sampling, self-distilled any-depth supervision, and a prior-regularised exit policy with an expected-depth ponder cost and optional cache-free halting. |
| [SAINT](whitepapers/saint.md) | Adaptive hierarchical discrete/continuous thought memory, curricula, policy learning, thought-prefix training and an optional bidirectional tree (v2), and ablations. |
| [AXIOM](whitepapers/axiom.md) | The connector algebra and domain-adaptive corpus codec: English operators, lossless dictionaries, DNA/protein packing, compression measurements and the evaluation protocol. |
| [NCM](whitepapers/ncm.md) | Multiscale residual VQ and parallel next-concept generation. |
| [AML and AMP](whitepapers/aml-amp.md) | The portable agent document language and the local HTTP/JSON runtime protocol. |
| [Swarm mission ledger](whitepapers/swarm-mission.md) | The bounded exploration graph, success criteria, peer traces, shared todolist, activity timeline and the member mission actions. |

## Runbooks and design notes

| Document | Contents |
| --- | --- |
| [setup.md](setup.md) | The cross-platform `mariana setup` command: pyenv, virtual environment, requirements profiles, extras and troubleshooting. |
| [packaging.md](packaging.md) | The `mstudio` command, PyInstaller binary, Linux AppImage, Flatpak, macOS app, Windows zip and per-user installer: build matrix, runtime bootstrap, release assets, self-update targets, metadata, install locations and limits. |
| [parallel-python.md](parallel-python.md) | The optional free-threaded (nogil) virtual environment, the `--nogil` lane, GPU wheels in that lane, the GIL/nogil benchmark, Studio's ordered lane-aware worker layer and its safety boundary. |
| [fast-training.md](fast-training.md) | Sprint-DRV flags, benchmark command, tradeoffs, and MoE kernels. |
| [cuda-training.md](cuda-training.md) | CUDA audit: accelerator paths, automatic compilation, FlashAttention/FlexAttention behaviour, measurements, verification and current limits. |
| [cf-loopt.md](cf-loopt.md) | CF-LoopT flags, warm starts, depth changes, metrics, ablations, and export limits. |
| [latent-language.md](latent-language.md) | SAINT commands, metrics, ablations, and limitations. |
| [axiom.md](axiom.md) | AXIOM commands, profiles, corpus cache, generation decoding, metrics, and limits. |
| [ncm.md](ncm.md) | NCM training/inference recipes, controls, and evaluation requirements. |
| [provider-login.md](provider-login.md) | Direct sign-in for subscription plans (Claude, Kimi, Gemini): flows, credential storage, Gemini Code Assist project setup and how to add a provider. |
| [skills-marketplace.md](skills-marketplace.md) | The open-source skills marketplace, the model-backed security review gate, installed-skill storage, system skill discovery, create/improve from typed or dictated instructions, the cached metadata skill graph and `skill.search`/`skill.read`, evaluate/improve/merge and the HTTP routes. |
| [themes.md](themes.md) | The Light, Dark, Paper, Forest, Rose and Midnight palettes, how themes are stored and how to add one. |
| [distillation.md](distillation.md) | Sequence-level distillation from a local or cloud teacher. |
| [export.md](export.md) | GGUF, ONNX and safetensors export, plus llama.cpp, Ollama and ONNX Runtime runners. |
| [update.md](update.md) | CLI and Studio update checks against GitHub releases, the git fast-forward, format-aware in-place updates and relaunches for AppImage/Flatpak/binary/macOS/Windows, and restart rules. |
| [low-vram.md](low-vram.md) | External-disk Common Corpus run with MoE + MTP + SAINT on an 8 GB GPU. |
| [low-vram-finetuning.md](low-vram-finetuning.md) | QLoRA/DoRA, fp16, auto batch/context sizing and large-dataset caps for fine-tuning on 6-8 GB GPUs. |
| [resource-safety.md](resource-safety.md) | RAM/VRAM preflight, CPU-only tests, OOM handling, canvas pixel budgets and the diagnostics for a desktop freeze. |
| [agentic.md](agentic.md) | Studio Agents workspace, AML/AMP quick loop, and security. |
| [agent-operations.md](agent-operations.md) | Untrusted-data framing, observation spill, traffic capture, shells, side questions, approvals, failover/telemetry, lessons, notifications, custom tools, mission archives and the external MCP server. |
| [fast-transfers.md](fast-transfers.md) | `download.fetch`: parallel range downloads, resume manifests, checksum verification, and help-derived Linux/Windows native tool commands. |
| [ide.md](ide.md) | The coding workspace and its `/api/ide` protocol. |
| [editing-performance.md](editing-performance.md) | Large-swarm code editing: measured I/O, worker and diagnostics costs, the pure-Python AST syntax validator, pyflakes cycle release, GC window, content-cached single-flight parsing, incremental Python syntax checking, trimmed diffs, pre-image caching and path-scoped cache invalidation. |
| [workbench.md](workbench.md) | The Studio-wide terminal, browser and assistant dock, floating and collapsible panels, page capture, downloads and skill drafting. |
| [remote.md](remote.md) | Remote servers and folders over SSH, SFTP, SCP, FTP and FTPS: encrypted connections, mirrored IDE workspaces, sync/conflict handling, remote tools and API routes. |
| [settings.md](settings.md) | The unified settings document, sections, validation, redaction and API. |
| [access-control.md](access-control.md) | Optional sign-in gate, default admin account, account and role management, non-expiring sessions, the lock screen, enforcement and recovery. |
| [integrations.md](integrations.md) | MCP servers and ACP agents: configuration, lifecycle, IDE tools, routes and the Mariana ACP agent. |
| [team.md](team.md) | Team rooms, connection methods (LAN, VoIP, Bluetooth, radio, satellite, MANET, Reticulum and more), presence, chat, WebRTC calls, screen sharing, VNC/RDP brokers and limits. |
| [syntax-highlighting.md](syntax-highlighting.md) | Nested-language tokenization for HTML, JavaScript templates, JSX/TSX and Markdown. |
| [architecture.md](architecture.md) | Studio runtime topology, unified feature contract, service/API/view/ability registries, request lifecycle, trust boundaries, persistence, concurrency, observability and the architecture audit. |
| [web-acceleration.md](web-acceleration.md) | Optional WebGPU/WASM chart acceleration, the static asset cache, and how to rebuild `chart.wasm`. |
| [frontend-performance.md](frontend-performance.md) | Streaming Markdown, token estimation, DOM construction, chart painting and highlighter hot paths: measured results and the rules that keep them fast. |
| [../architecture.txt](../architecture.txt) | The full implemented DRV-LM architecture tree. |
| [../README_training.md](../README_training.md) | Training quickstart and Studio training workflow. |

## Engineering standard

[`AGENTS.md`](../AGENTS.md) is the project's backend and frontend engineering
standard. It covers the package map, task router, naming, layering, error
contracts, security, tests, change recipes, the validation ladder, the release
checklist and the agent hand-off format. [`tests/test_standards.py`](../tests/test_standards.py)
enforces the checkable parts.

## Contributing

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) for setup, the test commands, and
the pull-request checklist. Security reports are covered by
[`SECURITY.md`](../SECURITY.md).
