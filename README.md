<p align="center">
  <a name="readme-top"></a>
  <img src="github-assets/banner.png" alt="Mariana Studio banner: the IDE with an autonomous agent panel and training metrics across light and dark themes" width="100%">
</p>
<h1 align="center">Mariana Studio</h1>
 
<p align="center">
  <em>Into The Depths of AI's Ocean</em>
</p>
<p align="center">
  <strong>A one-stop research and development studio for language models.</strong>
</p>
<p align="center">
  <a href="VERSION.txt"><img src="https://img.shields.io/badge/version-2.4.4-4c64c5?labelColor=2f343e" alt="Version 2.4.4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-4c64c5?labelColor=2f343e" alt="License: AGPL-3.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-4c64c5?labelColor=2f343e&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/devices-CUDA%20%7C%20XPU%20%7C%20MPS%20%7C%20CPU-4c64c5?labelColor=2f343e" alt="CUDA, XPU, MPS and CPU">
  <a href="https://github.com/CYFARE/Mariana-Studio/stargazers"><img src="https://img.shields.io/github/stars/CYFARE/Mariana-Studio?style=flat&labelColor=2f343e&color=4c64c5" alt="GitHub stars"></a>
</p>
<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#one-studio-the-whole-workflow">Workspaces</a> ·
  <a href="#backed-by-whitepapers">Whitepapers</a> ·
  <a href="docs/README.md">Docs</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="https://github.com/CYFARE/Mariana-Studio/issues">Issues</a>
</p>
---
 
Train a compact byte-level hybrid diffusion–autoregressive model from scratch,
fine-tune local or Hugging Face checkpoints, build and schedule agents, code in
an agentic IDE that can use any local or remote model, evaluate, and export to
GGUF, ONNX or safetensors — all from one local workspace.
 
> **Research you can run.** Every technique ships with a whitepaper, a runbook
> and the code that implements it.
 
## Why Mariana
 
<table>
  <tr>
    <td width="50%" valign="top">
      <p><b>🧭 One workspace</b></p>
      <p>Data, training, fine-tuning, agents, IDE, evaluation and deployment behind a single local UI.</p>
    </td>
    <td width="50%" valign="top">
      <p><b>🧾 Research with receipts</b></p>
      <p>Sprint-DRV, SAINT, AXIOM, NCM and AML/AMP each have a dedicated <a href="#backed-by-whitepapers">whitepaper and runbook</a>.</p>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <p><b>⚡ Small-GPU friendly</b></p>
      <p>Measured up to <b>5.57×</b> training throughput at <b>~61%</b> less peak memory on an 8&nbsp;GB consumer GPU. <a href="#sprint-drv-on-an-8-gb-gpu">See the numbers</a>.</p>
    </td>
    <td valign="top">
      <p><b>🖥️ Runs on what you have</b></p>
      <p>Automatic CUDA → Intel XPU → Apple MPS → CPU selection, with per-device mixed precision.</p>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <p><b>📦 Portable models</b></p>
      <p>Lossless AR export to GGUF, ONNX and safetensors, ready for llama.cpp, Ollama or ONNX Runtime.</p>
    </td>
    <td valign="top">
      <p><b>🤖 Local-first agents</b></p>
      <p>AML/AMP agent flows, swarms, schedules and a coding IDE with sandboxed abilities.</p>
    </td>
  </tr>
</table>
## One studio, the whole workflow
 
Seven workspaces share one local UI: three ways to get a model, three ways to
put it to work, and a Home dashboard with live telemetry.
 
```mermaid
flowchart LR
    subgraph build["Build"]
        models(["Models"])
        train(["Train"])
        finetune(["Fine-tune"])
    end
    subgraph use["Use"]
        agents(["Agents"])
        ide(["IDE"])
        deploy(["Deploy"])
    end
    models & train & finetune --> model{{"your models"}}
    model --> agents & ide & deploy
 
    classDef workspace fill:#4c64c5,stroke:#3f55b0,color:#ffffff
    classDef core fill:#2f343e,stroke:#61afef,color:#ffffff
    classDef group fill:none,stroke:#8b949e,stroke-dasharray:4 4
    class models,train,finetune,agents,ide,deploy workspace
    class model core
    class build,use group
```
 
| | Workspace | What it does |
| :-: | --- | --- |
| 🏠 | **Home** | Live GPU, memory, disk and job telemetry, recent work and quick actions. |
| 🧠 | **Models** | Discover and download checkpoints, GGUF/ONNX models, Hugging Face repos, Ollama and llama.cpp models, and OpenAI-compatible endpoints. Claude, Kimi and Gemini plans can also be connected with a direct sign-in instead of an API key. |
| 📈 | **Train** | Corpus inspection, Smart Options, Sprint-DRV/Legacy/NCM training, the AXIOM corpus codec, live loss and pause/save. |
| 🎛️ | **Fine-tune** | LoRA, final-layer or full fine-tuning for Mariana and Hugging Face models, with dataset discovery and a validated plan. |

| 🤖 | **Agents** | Canvas-first AML/AMP agent designer with debugger, schedules, templates and live runs. |
| 💻 | **IDE** | Agentic coding in project workspaces with skills, diagnostics, snapshots, revert and Ask/Edit/Auto modes. Remote folders open over SSH, SFTP, SCP, FTP or FTPS as local-speed mirrored workspaces with auto-push and conflict-aware sync. Panels resize, stack, swap sides and dock the terminal, browser and team room from top-right controls; the terminal accepts natural-language commands for review. MCP servers and ACP agents appear as agent tools, and VNC/RDP launch from the team panel. |
| 🧰 | **Workbench** | A Studio-wide dock available in every workspace: a persistent project terminal, the shared authenticated browser, and a Mariana assistant that can read the open page and terminal output. Panels float, collapse, dock and resize from every side. Capture a page as Markdown or draft a reviewed skill from it, including from Skills. |
| 🎛️ | **Unified settings** | One validated Settings workspace for appearance, workbench, MCP/ACP, team, access control, models, updates and about, with write-only secrets and admin-only writes. |
| 🔐 | **Access control** | Optional local sign-in gate for RDP or publicly reachable Studio: seeded `admin`/`admin`, admin-managed accounts and roles, PBKDF2 passwords, non-expiring HttpOnly sessions, and a server-enforced lock screen that leaves running jobs and streams untouched. |
| 👥 | **Team** | IDE team rooms with presence, chat, peer-to-peer voice/video/screen sharing over WebRTC, and platform VNC/RDP viewer brokers. Rooms can use LAN, SIP/VoIP, Bluetooth PAN, LoRa/packet radio, satellite, MANET, Reticulum, Yggdrasil, ZeroTier/Tailscale, Tor or serial links. |
| 🧩 | **Skills** | An open-source skill marketplace with a model-backed security review before load, plus create, evaluate, improve and merge from typed or dictated instructions. It discovers skills installed on the system in standard agent folders as well as `MARIANA_SKILL_DIRS`; a cached metadata graph lets the model search 10,000 installed skills and load only the ones a task needs. |
| 🚀 | **Deploy** | GGUF/ONNX/safetensors export, Ollama registration and an OpenAI-compatible local API. |
 
## Quick start
 
**1. Install**
 
```bash
git clone https://github.com/CYFARE/Mariana-Studio.git && cd Mariana-Studio
python mariana.py setup    # .venv + .venv-nogil + PyTorch/NumPy, on any OS
```
 
**2. Activate the environment (for direct pip/pytest)**
 
> [!NOTE]
> `python mariana.py ...` selects the free-threaded lane automatically. Activate
> it only when you run `pip`, `pytest` or `pyflakes` directly.
 
The free-threaded `.venv-nogil` lane is the default after setup.

| Shell | Command |
| --- | --- |
| Linux / macOS | `source .venv-nogil/bin/activate` |
| Windows (cmd) | `.venv-nogil\Scripts\activate` |
| Windows (PowerShell) | `.venv-nogil\Scripts\Activate.ps1` |

Use `.venv` instead when you deliberately want the GIL fallback; the wrapper
selects it automatically with `--gil`.
 
**3. Open the studio**
 
```bash
python mariana.py studio
```
 
`studio` opens Mariana Studio in its own app window when Chrome, Chromium or
Edge is installed, and serves an installable web-app manifest so the same app
window is available from the browser too. Without a Chromium browser it falls
back to the default browser tab; add `--no-browser` to skip opening it.

**Or install the single command `mstudio`** (like `zed` opens Zed):

```bash
python packages/install.py    # builds and installs mstudio for this user
mstudio                      # opens Studio; train/gen/export also pass through
```

The same launcher ships as a standalone binary, Linux AppImage, Flatpak, macOS
`mstudio.app` and Windows zip. Build or install any of them with
[`packages/build.py`](packages/README.md); the full matrix, data locations and
runtime bootstrap are in [docs/packaging.md](docs/packaging.md). `mstudio update`
and Studio's update panel update whichever format is installed in place and
relaunch it (see [docs/update.md](docs/update.md)).
 
Other commands worth knowing:
 
| Command | What it does |
| --- | --- |
| `python mariana.py` | Smoke-test train on the built-in demo corpus |
| `python -m mariana train --data corpus.txt` | Train on your own text |
| `python mariana.py update` | Update a checkout from the latest GitHub release |
| `mstudio update` | Update a checkout or packaged build in place and relaunch |
 
`setup` prefers [pyenv](https://github.com/pyenv/pyenv) (installing the
requested CPython line when it is missing), installs [uv](https://docs.astral.sh/uv/)
automatically when the free-threaded lane needs it, and always installs inside a
virtual environment, never into the system interpreter — so distributions that
mark Python as externally managed keep working. It creates both `.venv` (GIL
fallback) and `.venv-nogil` (free-threaded default), seeds pip into both and
verifies PyTorch/NumPy. The `mariana.py` wrapper then selects the verified
free-threaded lane on its own; direct `pip` and `pytest` commands, like the ones
under [Export](#export) and [Tests](#tests), rely on the activated environment.
 
<details>
<summary><b>Setup options and device selection</b></summary>
- **`setup --device cpu|cuda|xpu`** picks a requirements profile. Smaller
  CPU-only and Intel Arc installs use `requirements-cpu.txt` and
  `requirements-xpu.txt`.
- **`setup --extras export,data,finetune,browser`** adds optional tool groups;
  `browser` installs Playwright and the Chromium build used by the IDE browser panel.
- **`setup --no-nogil`** skips the free-threaded lane; **`--no-uv`** forbids the
  automatic uv download and uses an existing `python3.14t` or `.venv` fallback.
- **`--device cuda|xpu|mps|cpu`** overrides device selection, which is otherwise
  automatic: **CUDA → Intel XPU → Apple MPS → CPU**, with per-device mixed
  precision.
- **`MARIANA_NO_VENV=1`** keeps the current interpreter instead of a project
  environment.
Every flag is documented in [docs/setup.md](docs/setup.md).
 
</details>
> [!NOTE]
> **No checkpoints ship with the repository.** `trained-model/` is created on
> demand and is git-ignored.
 
## Backed by whitepapers
 
Each paper is a technical report for code in this repository; every measurement
states the hardware and protocol that produced it.
 
| Paper | What it covers | Receipts |
| --- | --- | --- |
| [**Sprint-DRV**](docs/whitepapers/sprint-drv.md) | Single-pass hybrid training: one backbone forward for prefix-AR, diffusion, verifier and MTP, with the legacy two-pass baseline and measured throughput/memory. | [runbook](docs/fast-training.md)&nbsp;·&nbsp;[code](mariana/train.py) |
| [**SAINT**](docs/whitepapers/saint.md) | Adaptive hierarchical discrete/continuous thought memory: curricula, policy learning, ablations and honest limits. | [runbook](docs/latent-language.md)&nbsp;·&nbsp;[code](mariana/saint.py) |
| [**AXIOM**](docs/whitepapers/axiom.md) | Connector algebra plus a domain-adaptive corpus codec: English operators, a lossless dictionary for any text and language, DNA/protein packing, an identity fallback, and the evaluation protocol. | [runbook](docs/axiom.md)&nbsp;·&nbsp;[code](mariana/axiom.py) |
| [**NCM**](docs/whitepapers/ncm.md) | Multiscale residual VQ and parallel next-concept generation. | [runbook](docs/ncm.md)&nbsp;·&nbsp;[code](mariana/ncm) |
| [**AML&nbsp;and&nbsp;AMP**](docs/whitepapers/aml-amp.md) | The portable agent document language and local HTTP/JSON runtime protocol. | [runbook](docs/agentic.md)&nbsp;·&nbsp;[code](mariana/agents) |
 
### Sprint-DRV on an 8 GB GPU
 
One of those measurements, from the
[Sprint-DRV paper](docs/whitepapers/sprint-drv.md#5-measurements):
 
| Trainer | byte-tokens/s | vs. original trainer | Peak CUDA memory |
| :-- | --: | :-- | --: |
| Original trainer | 30,024 | `███`&nbsp;1.00× | 1,645 MiB |
| Optimized legacy two-pass | 62,997 | `██████`&nbsp;2.10× | 1,482 MiB |
| Sprint-DRV `--fast` | 134,835 | `█████████████`&nbsp;4.49× | 819 MiB |
| **Sprint-DRV** `--fast` `--compile` | **167,132** | `████████████████`&nbsp;**5.57×** | **641 MiB** |
 
Measured on an 8 GB consumer laptop GPU (BF16) with the default dense
9M-parameter model, batch 16, context 256 and synthetic batches. A later audit
on PyTorch 2.15.0+cu132 with bucket-addressed conditioning and the compiled
Sprint-DRV objective measured **17.56 ms/step** (**233,248 byte-tokens/s**,
**620 MiB** peak), **7.77×** the original trainer; see
[docs/cuda-training.md](docs/cuda-training.md). These are throughput
measurements, not a claim of identical sample efficiency or final quality, and
compilation has a startup cost that pays off over a long run.
 
## Export
 
```bash
pip install -r requirements-export.txt
python -m mariana export --checkpoint trained-model/mariana.pt --format all --out exports
```
 
One command writes four files:
 
```text
exports/
├── mariana-f16.gguf             LLaMA-architecture GGUF, for llama.cpp and Ollama
├── Modelfile                    ready for Ollama
├── mariana.onnx                 ONNX model, for ONNX Runtime
└── mariana-llama.safetensors    LLaMA-format safetensors
```
 
The AR path is lossless by construction and verified by a numeric parity test.
Runner commands and caveats are in [docs/export.md](docs/export.md).
 
## Go deeper
 
| I want to… | Read |
| --- | --- |
| Set up a new machine | [Setup guide](docs/setup.md) |
| Install or package the `mstudio` command | [Packaging guide](docs/packaging.md) · [packages/](packages/README.md) |
| Train, fine-tune or distill | [Training guide](README_training.md) · [Distillation](docs/distillation.md) |
| Fine-tune on a 6-8 GB GPU | [Low-VRAM fine-tuning](docs/low-vram-finetuning.md) |
| Run Sprint-DRV, SAINT, AXIOM or NCM | [Sprint-DRV](docs/fast-training.md) · [SAINT](docs/latent-language.md) · [AXIOM](docs/axiom.md) · [NCM](docs/ncm.md) |
| Maximise CUDA training throughput | [CUDA training](docs/cuda-training.md) · [Sprint-DRV](docs/fast-training.md) |
| Keep the Studio frontend fast | [Frontend performance](docs/frontend-performance.md) |
| Scale large-swarm code editing | [Editing performance](docs/editing-performance.md) |
| Build agents or use the coding IDE | [Agents](docs/agentic.md) · [IDE](docs/ide.md) |
| Operate approvals, traffic, shells, failover or telemetry | [Agent operations](docs/agent-operations.md) |
| Work on remote servers or remote folders | [Remote servers and folders](docs/remote.md) |
| Add skills or change the palette | [Skills](docs/skills-marketplace.md) · [Themes](docs/themes.md) |
| Use the global terminal, browser or assistant | [Workbench](docs/workbench.md) |
| Configure Studio, accounts or MCP/ACP | [Settings](docs/settings.md) · [Access control](docs/access-control.md) · [Integrations](docs/integrations.md) |
| Run a team call, screen share or remote desktop | [Team](docs/team.md) |
| Export and serve | [Export guide](docs/export.md) |
| Update the checkout | [Update guide](docs/update.md) |
| Run MoE + MTP + SAINT on a small GPU | [Low-VRAM training](docs/low-vram.md) |
| Understand the architecture and engineering standard | [architecture.txt](architecture.txt) · [Studio architecture](docs/architecture.md) · [AGENTS.md](AGENTS.md) |
 
The full index is [docs/README.md](docs/README.md).
 
## Tests
 
```bash
python scripts/architecture.py      # architecture inventory and contract audit
python -m pytest -q                 # complete CPU suite
python -m pyflakes mariana tests    # unused imports and undefined names
```
 
Optional backends skip cleanly when their packages are not installed.
 
## License and citation
 
Mariana is licensed under **AGPL-3.0**; see [LICENSE](LICENSE). If you use it in
your work, cite [CITATION.cff](CITATION.cff). Contributions follow
[CONTRIBUTING.md](CONTRIBUTING.md); security reports follow
[SECURITY.md](SECURITY.md).
 
<p align="center">
  <sub>If Mariana is useful to you, a ⭐ helps others find it.</sub><br>
  <a href="#readme-top">↑ Back to top</a>
</p>
