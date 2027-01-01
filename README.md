# DGX Spark Cluster Toolkit

**Open-source interactive SSH TUI, PyQt5 telemetry GUI, multi-model on-demand gateway, Dual-Rail 200G RoCE optimizer, and diagnostics for single-node and dual-node NVIDIA DGX Spark (GB10) clusters.**

[![License: MIT](https://img.shields.io/badge/License-MIT-76b900.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-38bdf8.svg)](https://www.python.org/)
[![Release ZIP](https://img.shields.io/badge/Release-v1.4.0%20ZIP-a855f7.svg)](https://github.com/InterconnectedSystems/dgx-spark-toolkit/releases/latest)

![DGX Spark Cluster Telemetry & Control Deck — Desktop GUI](docs/screenshots/dashboard-overview.png)
*Desktop GUI (`spark-telemetry --gui`) — dark-obsidian PyQt5 dashboard with overlaid GPU (solid) & CPU (dashed) load/thermal curves (`All | GPU | CPU` toggle), Stack/CUDA inspector, `? Learn` mode, Request Inspector, and PDF export.*

![DGX Spark Telemetry — Interactive SSH Terminal UI](docs/screenshots/tui-overview.png)
*Interactive SSH TUI (`spark-telemetry`) — per-node GPU/CPU temps & utilization, rolling sparklines, KV & unified RAM bars, `Stack:` driver/CUDA summary, live `▶ IN-FLIGHT` banner, and always-visible `htop`-style bottom key legend.*

![Cluster Stack, CUDA & Model Runtime Versions — Desktop GUI](docs/screenshots/stack-env-dialog.png)
*3-Tab Stack & Runtime Versions Inspector (`Stack` button in GUI) — compares NVIDIA driver, Driver Max CUDA, Host CUDA (`nvcc`), Node 1 ↔ Node 2 sync, and per-model package versions across all configured runtimes.*

![Cluster Stack, CUDA & Model Runtime Versions — Interactive TUI](docs/screenshots/tui-stack-view.png)
*Interactive `[e]` Stack/CUDA TUI view (or one-shot `spark-telemetry --env`) — instant node-by-node drift detection and per-runtime package breakdown over SSH.*

<p align="center">
  <a href="https://github.com/InterconnectedSystems/dgx-spark-toolkit/releases/latest">
    <img src="docs/assets/download-latest-zip.svg" alt="Download Latest Release (.zip)" width="400">
  </a>
</p>

### Quick Install

```bash
unzip dgx-spark-toolkit-v1.4.0.zip && cd dgx-spark-toolkit
bash install.sh                                         # Guided all-in-one install (telemetry, gateway, diagnostics)
# Non-interactive single-node:  bash install.sh --yes
# Dual-node cluster (+ peer):   bash install.sh --peer user@10.77.0.2
```

---

## What's New in `v1.4.0`

- **GUI-Identical Multi-Page PDF Export from the SSH TUI (`[s]` Save PDF & `--pdf`):**
  - Adds a green **`s` Save PDF** keycap button to the TUI bottom key legend (keeping **`p` Pause** intact). Pressing **`s`** freezes the current telemetry snapshot, rolling 2×2 graph history (up to 5 minutes), and gateway request traces, then renders the **exact same dark-obsidian multi-page PDF as the PyQt5 GUI** (Page 1 full dashboard + graphs, Page 2+ expanded inference & tool-call rows) in an isolated headless `QT_QPA_PLATFORM=offscreen` subprocess — working cleanly over plain SSH without an X11/Wayland display.
  - Saves immediately to `~/Downloads/spark-telemetry-<model>-<timestamp>.pdf` with a live TUI status banner showing progress and the saved path.
  - Adds one-shot headless CLI export: `spark-telemetry --pdf [PATH]`.
- **PDF Header & Footer Elision Polish:** Prevents long `Stack:` CUDA version lines from overlapping page numbers or section titles on both GUI and TUI PDF exports.

### Previous Highlights (`v1.3.0`)

- **Zero-Overhead Per-Node CPU Utilization & Die Temperature (TUI & GUI):**
  - Pure kernel `/proc/stat` + pre-discovered sysfs thermal reads (~0.12 ms/poll, zero subprocesses, zero extra dependencies, zero extra HTTP/SSH calls) piggybacked onto `/mem` and `/spark/cluster-mem` (`s1_cpu` / `s2_cpu`).
  - Automatically targets GB10 ACPI CPU cluster zones (`TS0P`, `TS0E`, `TS1P`, `TS1E`, separate from `TGPU`/`TUNC`) with automatic fallback to `coretemp`, `k10temp`, `zenpower`, `cpu_thermal`, `x86_pkg_temp`, and `acpitz` on non-GB10 Linux hosts.
  - **GUI:** Overlays `Node 1` & `Node 2` CPU % and CPU °C as **dashed curves** directly onto the existing `0–100` **Dual-Node GB10 GPU / CPU & Thermals** graph (solid = GPU, dashed = CPU, clean 2-row legend, plus a 1-click **`All | GPU | CPU`** filter button), alongside per-node `CPU XX% YY°C` in the Node Health panel and top GPU/Compute KPI subtitle.
  - **TUI:** Adds a crisp, color-coded `CPUs: N1 XX% YY°C · N2 XX% YY°C` readout in Cluster Overview, with automatic peer fallback so both nodes appear even before a gateway restart.
- **Compact-by-Default TUI (`--full` & `[c]` toggle) + Accurate Model Uptime:** Starts in clean 2-column Compact mode (`--full` launches wide 4-column, `[c]` toggles live), and resolves model uptime uniformly across WarpGrid, vLLM, TensorFold, `ds41-fast`, PlusTen, llama.cpp, and SGLang using engine metrics, `process_start_time_seconds`, or `spark-gateway` `last_transition_ts` (showing `Up --` when offline).
- **Always-Visible `htop`-Style Bottom Key Legend (TUI):** Markup-safe keycap badges along the bottom of every TUI screen (`main`, `env`, `switch`, `inspect`, and `--once`) with height-aware Recent Requests row capping so the key legend never clips off-screen.
- **Refreshed Overview & Stack/CUDA Showcase Screenshots:** Updated `dashboard-overview.png` and `tui-overview.png` plus new `stack-env-dialog.png` and `tui-stack-view.png` generated offscreen via `scripts/render-showcase.py`.

### Highlights from `v1.2.0`

- **Cluster CUDA, NVIDIA Driver & Per-Model Package Telemetry (TUI & GUI):**
  - New shared `telemetry/spark_env.py` prober + authenticated `GET /spark/env` gateway endpoint and peer `/mem` `env` block expose live **NVIDIA driver**, **Driver Max CUDA**, **Host CUDA SDK (`nvcc` / `cudart`)**, **DGX OS / Kernel**, **Docker / Container Toolkit**, **RDMA (`rdma-core`)**, and **per-model runtime stacks** (`ds41-fast`, `TensorFold`, `PlusTen m5f`, `WarpGrid`, `vLLM`, and custom/external runtimes) with key libraries (`PyTorch`, `NCCL`, `cuDNN`, `cuBLAS`, `TensorRT`, `Triton`, `FlashInfer`, `b12x`, `CUTLASS DSL`, `GDRCopy`, `OpenMPI`, `DOCA`, `Transformers`, `Safetensors`, plus `TensorFlow` if installed).
  - **Interactive TUI:** Always-visible `Stack:` summary line in the Services panel (with amber `⚠ DRIFT` badge on Node 1 vs. Node 2 mismatch), responsive **`[e]` Stack/CUDA** overlay (`[r]` force refresh), an always-visible **htop-style bottom keycap legend** (height-aware row capping so keys never clip off-screen), one-shot **`spark-telemetry --env`** CLI flag, and full `"env"` block in `--json`.
  - **PyQt5 Desktop GUI:** Clickable bottom-left `Stack:` summary line, top-bar **`Stack`** button opening a 3-tab **`StackEnvDialog`** (*Model Runtimes & Packages*, *Cluster Nodes N1 vs N2*, *Raw Env JSON*) with async refresh and JSON copy, updated `? Learn` popover, and Stack/CUDA metadata in PDF exports.
  - **Zero-Interference Probing:** Docker image Python package inspection is strictly gated on cluster idle (`active_leases == 0` and not switching), runs one probe at a time (`--network=none --read-only --cpus=1 --memory=512m --pids-limit=64`, no `--gpus`), and caches permanently per Docker image SHA-256.

### Highlights from `v1.1.2`

- **Total Context Display (TUI & GUI):** `spark-telemetry` now extracts active model `context_length` / `max_model_len` from `/v1/models`, `spark-gateway`, and engine runtime metadata and renders it across the TUI header (`1.05M ctx`), a dedicated `Context:` line in **Inference & KV** (`<active> / <max>` or `<max> max`), the `▶ IN-FLIGHT` banner, Request Inspector, and the PyQt5 GUI (**Model header**, **Slots & KV card**, **Prompt Analytics strip**, **LIVE NOW badge**, and `? Learn` popover).
- **Accurate Dual-Node Cluster Wattage & GPU Telemetry:** `spark-gateway` now exposes cached Node 1 GPU metrics (`s1_gpu`) in `/spark/cluster-mem`. Running `spark-telemetry` from Node 2 or a remote workstation over SSH now displays true Node 1 + Node 2 GPU stats and combined cluster wattage (never duplicating Node 2 onto Node 1), fixes single-node GPU utilization averaging in the GUI, and includes a throttled DAC SSH fallback when connected to an un-restarted gateway.
- **Per-Node NVMe Storage Telemetry (TUI & GUI):** `node-mem-agent.py` and `spark-gateway` now report per-node NVMe usage (`s1_disk` + `s2_disk`), rendered as `N1 NVMe` / `N2 NVMe` in the TUI and combined `N1 · N2` storage readouts in the GUI.

### Highlights from `v1.1.1`

- **One-Command All-in-One Installer (`install.sh`):** Included right at the root of the release ZIP and repo. Installs Python dependencies (`python3-rich`, `python3-pyqt5`), bootstraps `~/.config/dgx-spark-toolkit/cluster.env` (without overwriting existing config), installs Telemetry + desktop icon (+ optional `--peer` sync), installs `spark-gateway` & `spark-switch` with a `0600` API key, and links `spark-gpu-check`, `spark-bench-perf`, and `spark-verify-lan` into `~/.local/bin` — plus clean `--uninstall` and `--dry-run`.
- **Enhanced Interactive SSH TUI (`spark-telemetry`):** Designed for monitoring over SSH alongside coding sessions (`tmux` / Windows Terminal / macOS Terminal). Includes rolling throughput/GPU/RDMA sparklines, color-coded KV & unified RAM bars, live `▶ IN-FLIGHT` phase banner, an interactive **Request Inspector** (`↑/↓` + `Enter`), a built-in **`m` `spark-switch` Model Manager overlay** (switch or unload models without leaving telemetry), plus `--compact` and `--ascii` modes (with fixed Rich footer keybind rendering). The `aarch64` **PyQt5 Desktop GUI (`--gui`) remains unchanged**.
- **New Engine Support:** Native Prometheus parsers and telemetry for **PlusTen / Mistral-5-Flash (`m5f_*` MTP + Copy Draft)**, **ds41-fast (`ds41_*` SAM + VMM KV)**, and **TensorFold (`tensorfold:*`)**, alongside **vLLM**, **WarpGrid**, **llama.cpp**, **SGLang**, and **Ollama / Generic OpenAI**.
- **Custom Models & Custom Ports Out of the Box:**
  - `spark-gateway` now supports `"runtime": "external"` (proxy any already-running local OpenAI server on any port without lifecycle stop/start) and `"runtime": "command"` (custom `start_cmd` / `stop_cmd` on any port), plus pre-flight `model_dir` validation, Anthropic `/v1/messages` passthrough, and Responses API repetition-loop recovery.
  - All CLI tools (`spark-telemetry`, `spark-switch`, `spark-gateway`, `bench-perf.py`, `spark-gpu-check`, `verify-lan.py`) automatically load `~/.config/dgx-spark-toolkit/cluster.env` and honor custom `GATEWAY_PORT`, `SPARK_GATEWAY_URL`, `VLLM_PORT`, and `SPARK_KEY_PATH`.
  - `spark-telemetry` auto-discovers the active backend port from `spark-gateway` and falls back to probing common local ports (`:8000`, `:4000`, `:8080`, `:11434`, `:30000`, `:8888`, `:8889`, `:8199`).
- **Fresh DGX Spark Onboarding Fixes:** Fixed symlink `realpath` resolution for `~/.local/bin/spark-switch` and `spark-gateway`, automatic `0600` API key generation in `install-gateway.sh`, single-Spark peer-probe backoff (`PEER_MEM_URL="none"`), `sudo` `cluster.env` resolution in `optimize-cluster.sh`, `systemd` boot ordering fix (`After=network-online.target`), and `--peer` `cluster.env` sync.

---

## Why This Toolkit Exists

Running large local AI models across one or two **NVIDIA DGX Spark (GB10, 121.7 GiB unified RAM per node)** systems involves moving parts that standard GPU monitors don't surface together: speculative decoding efficiency (MTP / DSpark / SAM / Copy Draft / Eagle), KV cache utilization, prefix cache savings, Dual-Rail 200GbE Socket-Direct RoCE balance, combined dual-node unified memory, GPU boost-clock throttle guards, and live visibility into what the model is actually doing mid-prompt.

This repository packages the complete, battle-tested toolset — **100% private, loopback-by-default, zero cloud telemetry** — with one-command installers and a ready-to-download release ZIP.

---

## Flagship Tool: DGX Spark Telemetry & Control Deck (`telemetry/`)

A universal, cross-engine **Interactive SSH TUI (Rich)** and **Desktop GUI (PyQt5 Dark-Obsidian)** observability & model-control dashboard designed for both cluster engineers and newcomers.

### Engine & Platform Compatibility

| Engine / Backend | Auto-Detected Metrics | Model Switching | Live Prompt & Tool Tracing |
| --- | --- | --- | --- |
| **vLLM** (`b12x`, FP4/FP8, MTP) | Live/avg tok/s, prefill tok/s, ITL, 5-step MTP waterfall, KV %, preemptions, prefix hit % | Via `spark-gateway` | Via `spark-gateway` |
| **PlusTen** (`Mistral-5-Flash` TP2) | `m5f_*` KV chunks, 6-position MTP + Copy Draft acceptance, decode tok/s, prefix checkpoints | Via `spark-gateway` | Via `spark-gateway` |
| **ds41-fast** (`DeepSeek-V4.1-Flash`) | `ds41_*` VMM KV pool, SAM + draft acceptance, prefix reuse, vision cache, fault counters | Via `spark-gateway` | Via `spark-gateway` |
| **TensorFold** (`EXL3`) | `tensorfold:*` FP8 MLA KV, decode/prefill tok/s, MTP acceptance, active lanes | Via `spark-gateway` | Via `spark-gateway` |
| **WarpGrid** (`EXL3`, DSpark) | Live/avg tok/s, DSpark accept rate, KV %, prefix hit %, journal request log | Via `spark-gateway` | Via `spark-gateway` |
| **llama.cpp** (`llama-server`) | Prometheus `/metrics` (`llamacpp:*`), slot activity, KV cache, tok/s | Direct / Gateway | Via `spark-gateway` |
| **SGLang** | Prometheus `/metrics` (`sglang:*`), Eagle speculation, KV usage | Direct / Gateway | Via `spark-gateway` |
| **Ollama / Generic OpenAI API** | `/v1/models` health + universal `spark-gateway` tracing | Direct / Gateway | Via `spark-gateway` |

- **Platforms:** Linux (NVIDIA GB10 / CUDA, ROCm, RDMA/RoCE), macOS (Apple Silicon unified memory), and Windows.

---

### Interactive SSH Terminal UI (`spark-telemetry`)

Run `spark-telemetry` directly in any SSH terminal (including Windows Terminal / PowerShell over SSH alongside a coding agent):

```bash
spark-telemetry                                    # Interactive SSH TUI (compact 2-column default)
spark-telemetry --full                             # Start in wide 4-column layout (or press [c] live)
spark-telemetry --ascii                            # Pure ASCII bars/sparklines (for basic terminals)
spark-telemetry --url http://127.0.0.1:8080        # Point directly at a custom backend port
spark-telemetry --gateway-url http://127.0.0.1:4100 # Point at a custom spark-gateway port
spark-telemetry --once                             # Single static snapshot
spark-telemetry --pdf                              # Headless GUI-style multi-page PDF snapshot (optional PATH)
spark-telemetry --json                             # Machine-readable JSON snapshot
```

**Interactive Keybindings (SSH TUI):**
- **`↑` / `↓` (or `j` / `k`)** — Select a row in Recent Inference Requests (or scroll inside Inspector / select a model in Switcher).
- **`Enter` (or `i`)** — Open the **Request Inspector** for the selected request (full prompt, tool calls, reasoning trace, output, and token/cache stats).
- **`m`** — Open the built-in **`spark-switch` Model Manager** overlay (`Enter` to non-interruptively switch models, `u` to unload GPU RAM, `r` to refresh, `Esc`/`m` to return).
- **`e`** — Open the **Cluster Stack, CUDA & Model Runtime Versions** overlay (`r` to refresh, `Esc`/`e` to return).
- **`s`** — **Save PDF** — export the GUI-identical multi-page PDF report headlessly to `~/Downloads/spark-telemetry-<model>-<timestamp>.pdf`.
- **`c`** — Toggle between Compact 2-column (default) and Full 4-column layout.
- **`p`** — Pause / resume live sampling.
- **`r`** — Force immediate refresh.
- **`q`** — Quit cleanly.

---

### Desktop GUI (`spark-telemetry --gui`) Capabilities

#### 1. Six Real-Time KPI Cards
- **Decode Speed** — Live token generation rate (`t/s`), session average, inter-token latency (`ms/t`), and prompt prefill throughput (`Pre K/s`).
- **MTP / DSpark / SAM / Copy Draft / Eagle Speculation** — Tokens accepted per forward step (`X.XX /step`), overall acceptance %, total session output tokens, and a **draft acceptance waterfall** (`P1` → `P5`/`P6`).
- **Slots & KV Cache** — Active concurrent slots (`X/Y`), KV cache token footprint vs. total pool capacity, completed requests, and an automatic amber alert if preemptions occur.
- **Prompt & Prefix Cache** — Prefix cache hit rate (%), average prompt size, newly computed vs. cached tokens reused, and prefill compute time saved.
- **Cluster GPUs & Power** — Combined dual-node wattage (`W`), energy efficiency (`tok/W`), per-node boost clocks (`MHz`) and chip temperatures (`°C`), plus an automatic **red thermal-throttle guard** if either GPU dips below `1800 MHz` under load.
- **Cluster Memory** — Combined unified RAM across both Sparks (`243 GiB` total), per-node OS headroom (`S1` / `S2` free GiB), and swap tracking.

#### 2. Four Smooth Anti-Aliased Graphs (`1m` / `5m` / `15m` Windows)
- **Inference Throughput (tok/s):** Live curve vs. session average baseline + window peak.
- **Dual-Node GB10 GPU & Thermals:** Both GPUs' utilization (`S1%`, `S2%`) and temperatures (`S1°C`, `S2°C`) overlaid so dual-node balance is obvious at a glance.
- **Dual-Rail RoCE Bandwidth (MB/s):** Real-time RX+TX throughput across both ConnectX-7 Socket-Direct PCIe rails (`rocep1s0f0` and `roceP2p1s0f0`) sharing a single 200GbE QSFP112 DAC cable.
- **Cluster Memory & KV Context:** Combined RAM stability (leak detector) alongside active KV cache size in thousands of tokens.

#### 3. Built-In Novice-Friendly `? Learn` Mode & 12 Live `ⓘ` Guides
Every KPI card, graph, and bottom panel includes a subtle circled **`ⓘ`** badge. Clicking **`? Learn`** in the top header illuminates all 12 badges with a gentle breathing glow so anyone new to LLM clusters knows where to click.

![Learn Mode Glowing Info Badges](docs/screenshots/dashboard-learn-mode.png)

Clicking any **`ⓘ`** opens a floating dark-glass overlay that translates **your live cluster numbers right now** into plain English:

![Live-Annotated Floating Info Popovers](docs/screenshots/metric-guide-popover.png)

#### 4. `LIVE NOW` Activity Banner & 4-Tab Request Inspector
When routed through `spark-gateway`, the dashboard shows **exactly what the AI is doing at any second** — `● PREFILLING`, `● THINKING`, `● CALLING <tool_name>`, or `● WRITING` — with a rolling live snippet.

Clicking the `LIVE NOW` banner or any row in the recent inference table opens the **4-Tab Request Inspector** (in-RAM only, never written to disk, with a one-click `Redact text` privacy toggle):

![4-Tab Request Inspector](docs/screenshots/request-inspector.png)

#### 5. Instant Multi-Page Dark-Obsidian PDF Snapshot Exporter
Clicking **`PDF`** in the header freezes both the dashboard layout and every full inference trace at the millisecond of button press, generating a crisp, dark-themed Landscape Letter PDF:

![Multi-Page PDF Report Preview](docs/screenshots/pdf-report-preview.png)

---

## Fresh DGX Spark Quick Start (Single-Node or Dual-Node)

```bash
# Option A — Download & extract the release ZIP
unzip dgx-spark-toolkit-v1.4.0.zip && cd dgx-spark-toolkit

# Option B — Clone via Git
git clone https://github.com/InterconnectedSystems/dgx-spark-toolkit.git && cd dgx-spark-toolkit

# Run the unified installer (installs Python deps, cluster.env, telemetry, gateway & diagnostics)
bash install.sh                                         # Interactive guided setup
bash install.sh --yes                                   # Non-interactive single-node setup
bash install.sh --peer user@10.77.0.2                   # Dual-node cluster (+ peer telemetry & node-mem agent)
bash install.sh --gateway-port 4100 --enable-gateway    # Custom gateway port + start systemd user service

# Launch immediately (auto-detects running vLLM, Ollama, llama.cpp, SGLang, PlusTen, ds41-fast, TensorFold)
export PATH="$HOME/.local/bin:$PATH"
spark-telemetry          # Interactive SSH TUI
spark-telemetry --gui    # Desktop GUI (on local display / VNC)
spark-gpu-check          # Verify GB10 clocks & thermals
```

### Enabling the Gateway & Individual Component Installers (Optional)

`bash install.sh` already installs `spark-gateway`, `spark-switch`, a `0600` API key, `gateway/models.json`, and `spark-gateway.service`. To enable the gateway after editing `gateway/models.json`:

```bash
systemctl --user enable --now spark-gateway.service
sudo loginctl enable-linger "$USER"   # Keep user services alive after SSH logout
spark-switch status
spark-switch test
```

You can also install individual components standalone if you prefer:
```bash
bash telemetry/install-telemetry.sh [--peer user@10.77.0.2 --ssh-key ~/.ssh/id_ed25519_spark_peer]
bash gateway/install-gateway.sh
```

---

## Using Custom Models & Custom Ports

You do **not** need our specific model list or default ports (`:4000`, `:8000`) to use this toolkit:

1. **Custom Gateway Port:** Edit `~/.config/dgx-spark-toolkit/cluster.env` and set `GATEWAY_PORT="4100"` (or `SPARK_GATEWAY_URL="http://127.0.0.1:4100"`). Restart `spark-gateway.service`. Every CLI tool (`spark-telemetry`, `spark-switch`, `bench-perf.py`, `verify-lan.py`) automatically reads `cluster.env`, or you can override per command with `--gateway-url http://127.0.0.1:4100`.
2. **Already-Running Server on Any Port (`"runtime": "external"`):** Add an entry to `gateway/models.json` with `"runtime": "external"`, `"port": 11434` (Ollama), `8080` (`llama-server`), `30000` (SGLang), etc., `"no_auth": true` if your backend doesn't require a Bearer key, and `"enabled": true`. Run `spark-switch reload`. `spark-gateway` proxies requests, captures live traces for the Request Inspector, and never stops your external server.
3. **Custom On-Demand Launcher (`"runtime": "command"`):** Add `"runtime": "command"`, `"port": <your_port>`, `"start_cmd": [...]`, `"stop_cmd": [...]`, and `"model_dir": "/path/to/weights"` in `gateway/models.json`. `spark-gateway` validates `model_dir` before launch and manages switching + idle auto-unload automatically.
4. **Telemetry Without `spark-gateway`:** Just run `spark-telemetry` (auto-probes common local ports) or `spark-telemetry --url http://127.0.0.1:<your_port>`.

---

## Archive Layout & Tool Summary

Download the ready-to-use release archive from the [Latest GitHub Release](https://github.com/InterconnectedSystems/dgx-spark-toolkit/releases/latest) or [`dist/dgx-spark-toolkit-v1.4.0.zip`](dist/dgx-spark-toolkit-v1.4.0.zip) (with SHA-256 verification in [`dist/dgx-spark-toolkit-v1.4.0.zip.sha256`](dist/dgx-spark-toolkit-v1.4.0.zip.sha256)), or clone this repository.

```text
dgx-spark-toolkit/
├── README.md                          # Full documentation & screenshots
├── LICENSE                            # MIT License
├── install.sh                         # One-command all-in-one installer & --uninstall
├── config/
│   └── cluster.env.example            # Cluster hostnames, DAC IPs, custom ports & SSH config
├── telemetry/                         # Flagship Telemetry & Control Deck
│   ├── spark-telemetry.py             # Interactive SSH TUI + PyQt5 GUI + PDF exporter + Learn mode
│   ├── node-mem-agent.py              # Lightweight read-only peer node memory/GPU HTTP reporter
│   ├── install-telemetry.sh           # Universal installer (CLI, GUI icon, .desktop, --peer sync)
│   ├── assets/                        # Scalable SVG app icon & .desktop template
│   └── systemd/                       # spark-node-mem.service user unit
├── gateway/                           # Multi-Model On-Demand Gateway & CLI Switcher
│   ├── spark-gateway.py               # OpenAI + Anthropic lifecycle proxy + loop guard + in-RAM tracer
│   ├── spark-switch                   # Operator CLI (status, use, unload, idle, enable/disable, reload, test)
│   ├── models.example.json            # Disabled template registry (external, command, vLLM, WarpGrid)
│   ├── install-gateway.sh             # Installs spark-gateway & spark-switch + 0600 key + systemd unit
│   ├── test-gateway.py                # 14-test offline fake-worker acceptance suite
│   └── systemd/                       # spark-gateway.service user unit
├── cluster/                           # Dual-Node RoCE & Engine Controllers
│   ├── optimize-cluster.sh            # Single-cable Socket-Direct Dual-Rail RDMA (MTU 9000) setup
│   ├── dual-vllm.sh                   # Parameterized 2-node Docker vLLM launcher (DAC-pinned)
│   └── warpgrid-model.sh              # Parameterized TP=1 / TP=2 WarpGrid launcher
├── diagnostics/                       # Verification, Benchmarking & Encrypted Backups
│   ├── spark-gpu-check                # Dual-node GB10 SM clock, thermal & throttle verifier
│   ├── test-gpu-check.py              # Unit tests for clock/throttle classification bands
│   ├── bench-perf.py                  # Controlled 1-cold + 3-warm tok/s & TTFT benchmark
│   ├── lan-backup.sh                  # AES-256-CBC (PBKDF2) Open WebUI backup & restore verify
│   └── verify-lan.py                  # Strict TLS, listener-isolation, RBAC & cancel verifier
├── docs/screenshots/                  # Synthetic showcase screenshots
└── scripts/                           # Repo maintenance & audit utilities
    ├── render-showcase.py             # Reproduces all 8 synthetic screenshots offscreen
    ├── build-release-zip.sh           # Rebuilds dist/dgx-spark-toolkit-v1.4.0.zip + .sha256
    ├── test-install.sh                # Isolated offline verification suite for install.sh
    └── pii-audit.sh                   # Automated zero-PII & secret scanner for repo & ZIP
```

---

## Running Automated Tests & Audits

All unit tests run offline (no GPUs required):

```bash
bash scripts/test-install.sh          # Isolated install.sh + --uninstall verification
python3 gateway/test-gateway.py       # 14/14 fake-worker gateway, symlink & custom-port tests
python3 diagnostics/test-gpu-check.py # GB10 clock & throttle band regression tests
bash scripts/pii-audit.sh             # Scans repo and release ZIP for secrets/PII
```

To cleanly uninstall all launchers, desktop icons, and systemd user units:
```bash
bash install.sh --uninstall
```

---

## Privacy & Security Posture

- **Loopback-by-default:** Inference backends and `spark-gateway` bind strictly to `127.0.0.1`. Inter-node traffic stays on your private point-to-point DAC subnet.
- **In-RAM-only request tracing:** Full prompts, reasoning traces, and tool arguments captured by `spark-gateway` live in a bounded in-memory ring buffer and are never persisted to disk unless you explicitly click **PDF**.
- **Zero phone-home:** No external analytics, telemetry endpoints, or cloud dependencies.

---

## License

Released under the [MIT License](LICENSE).
