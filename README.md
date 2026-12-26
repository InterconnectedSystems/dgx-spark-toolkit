# DGX Spark Cluster Toolkit

**Open-source telemetry GUI, multi-model on-demand gateway, Dual-Rail 200G RoCE optimizer, and diagnostics for single-node and dual-node NVIDIA DGX Spark (GB10) clusters.**

[![License: MIT](https://img.shields.io/badge/License-MIT-76b900.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-38bdf8.svg)](https://www.python.org/)
[![Release ZIP](https://img.shields.io/badge/Release-v1.0.0%20ZIP-a855f7.svg)](dist/dgx-spark-toolkit-v1.0.0.zip)

![DGX Spark Cluster Telemetry & Control Deck](docs/screenshots/dashboard-overview.png)

---

## Why This Toolkit Exists

Running large local AI models across one or two **NVIDIA DGX Spark (GB10, 121.7 GiB unified RAM per node)** systems involves moving parts that standard GPU monitors don't surface together: speculative decoding efficiency (MTP / DSpark / Eagle), KV cache utilization, prefix cache savings, Dual-Rail 200GbE Socket-Direct RoCE balance, combined dual-node unified memory, GPU boost-clock throttle guards, and live visibility into what the model is actually doing mid-prompt.

This repository packages the complete, battle-tested toolset — **100% private, loopback-by-default, zero cloud telemetry** — with a one-command desktop installer and a ready-to-download release ZIP.

---

## Flagship Tool: DGX Spark Telemetry & Control Deck (`telemetry/`)

A universal, cross-engine **CLI (Rich)** and **Desktop GUI (PyQt5 Dark-Obsidian)** observability & model-control dashboard designed for both cluster engineers and newcomers.

### Engine & Platform Compatibility

| Engine / Backend | Auto-Detected Metrics | Model Switching | Live Prompt & Tool Tracing |
| --- | --- | --- | --- |
| **vLLM** (`b12x`, FP4/FP8, MTP) | Live/avg tok/s, prefill tok/s, ITL, 5-step MTP waterfall, KV %, preemptions, prefix hit % | Via `spark-gateway` | Via `spark-gateway` |
| **WarpGrid** (EXL3, DSpark) | Live/avg tok/s, DSpark accept rate, KV %, prefix hit %, journal request log | Via `spark-gateway` | Via `spark-gateway` |
| **llama.cpp** (`llama-server`) | Prometheus `/metrics` (`llamacpp:*`), slot activity, KV cache, tok/s | Direct / Gateway | Via `spark-gateway` |
| **SGLang** | Prometheus `/metrics` (`sglang:*`), Eagle speculation, KV usage | Direct / Gateway | Via `spark-gateway` |
| **Generic OpenAI API** | `/v1/models` health + universal `spark-gateway` tracing | Direct / Gateway | Via `spark-gateway` |

- **Platforms:** Linux (NVIDIA GB10 / CUDA, ROCm, RDMA/RoCE), macOS (Apple Silicon unified memory), and Windows.

---

### Full Capability Breakdown

#### 1. Six Real-Time KPI Cards
- **Decode Speed** — Live token generation rate (`t/s`), session average, inter-token latency (`ms/t`), and prompt prefill throughput (`Pre K/s`).
- **MTP / DSpark / Eagle Speculation** — Tokens accepted per forward step (`X.XX /step`), overall acceptance %, total session output tokens, and a **5-step draft acceptance waterfall** (`P1` → `P5`).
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

Clicking any **`ⓘ`** opens a floating dark-glass overlay that translates **your live cluster numbers right now** into plain English (e.g., converting `tok/s` into words/sec vs. human reading speed, explaining KV cache and prefix hits without jargon, and showing "What's healthy" rules of thumb):

![Live-Annotated Floating Info Popovers](docs/screenshots/metric-guide-popover.png)

#### 4. `LIVE NOW` Activity Banner & 4-Tab Request Inspector
When routed through `spark-gateway` (`127.0.0.1:4000`), the dashboard shows **exactly what the AI is doing at any second** — `● PREFILLING`, `● THINKING`, `● CALLING <tool_name>`, or `● WRITING` — with a rolling live snippet.

Clicking the `LIVE NOW` banner or any row in the recent inference table opens the **4-Tab Request Inspector** (in-RAM only, never written to disk, with a one-click `Redact text` privacy toggle):
- **Overview & Tool Calls** — Latest prompt, every invoked tool call with pretty-printed JSON arguments, and attached tool schemas.
- **Full Prompt & Turns** — Complete multi-turn message history (`system`, `user`, `assistant`, `tool`).
- **Reasoning & Output** — Separate reasoning/thought trace and assistant response text.
- **Raw Trace JSON** — Full structured trace with one-click copy.

![4-Tab Request Inspector](docs/screenshots/request-inspector.png)

#### 5. Instant Multi-Page Dark-Obsidian PDF Snapshot Exporter
Clicking **`PDF`** in the header freezes both the **exact dashboard layout** and **every full inference trace** at the millisecond of button depression (before the Save dialog opens), generating a crisp, dark-themed Landscape Letter PDF:
- **Page 1:** Full-bleed dashboard overview snapshot with timestamp, host, and active engine metadata.
- **Page 2+:** Automatically paginated expanded cards for every captured inference row — prompts, pretty-printed tool-call JSON, reasoning traces, outputs, and conversation turn summaries with clean page continuations.

![Multi-Page PDF Report Preview](docs/screenshots/pdf-report-preview.png)

#### 6. Header Model Control Deck
Switch between local models (`Switch`), unload the active model to reclaim RAM (`Unload`), and monitor the idle auto-unload countdown (`Idle: 14m02s`) directly from the header bar.

---

### Installing the Telemetry Tool (GUI Icon + App Menu + Peer Node)

The included installer (`telemetry/install-telemetry.sh`) sets up the CLI command (`spark-telemetry`), GUI launcher (`spark-telemetry-gui`), scalable SVG icon, Linux desktop application menu entry, and Desktop shortcut:

```bash
# 1. Check optional Python dependencies (Ubuntu/Debian: sudo apt install -y python3-pyqt5 python3-rich)
bash telemetry/install-telemetry.sh --check-deps

# 2. Install locally on Node 1 (CLI + GUI + SVG icon + App Menu & Desktop shortcut)
bash telemetry/install-telemetry.sh

# 3. Optional: Also install on Node 2 and enable its read-only DAC memory/GPU agent (port 4001)
bash telemetry/install-telemetry.sh --peer user@10.77.0.2 --ssh-key ~/.ssh/id_ed25519_spark_peer

# 4. Launch GUI or terminal dashboard
spark-telemetry --gui      # Desktop GUI (or click the "DGX Spark Telemetry" icon)
spark-telemetry            # Live Rich terminal dashboard
spark-telemetry --once     # Single terminal snapshot
spark-telemetry --json     # Raw JSON output for scripting
```

To cleanly remove all launchers and desktop icons:
```bash
bash telemetry/install-telemetry.sh --uninstall
```

---

## High-Level Breakdown of the Toolkit & Release ZIP

Download the ready-to-use release archive directly from [`dist/dgx-spark-toolkit-v1.0.0.zip`](dist/dgx-spark-toolkit-v1.0.0.zip) (with SHA-256 verification in [`dist/dgx-spark-toolkit-v1.0.0.zip.sha256`](dist/dgx-spark-toolkit-v1.0.0.zip.sha256)), or clone this repository.

### Archive Layout

```text
dgx-spark-toolkit/
├── README.md                          # Full documentation & screenshots
├── LICENSE                            # MIT License
├── config/
│   └── cluster.env.example            # Optional cluster hostnames, DAC IPs & SSH config
├── telemetry/                         # Flagship Telemetry & Control Deck
│   ├── spark-telemetry.py             # Cross-engine CLI + PyQt5 GUI + PDF exporter + Learn mode
│   ├── node-mem-agent.py              # Lightweight read-only peer node memory/GPU HTTP reporter
│   ├── install-telemetry.sh           # Universal installer (CLI, GUI icon, .desktop, --peer sync)
│   ├── assets/                        # Scalable SVG app icon & .desktop template
│   └── systemd/                       # spark-node-mem.service user unit
├── gateway/                           # Multi-Model On-Demand Gateway & CLI Switcher
│   ├── spark-gateway.py               # OpenAI-compatible lifecycle proxy + in-RAM request tracer
│   ├── spark-switch                   # Operator CLI (status, use, unload, idle, models, reload)
│   ├── models.example.json            # Template registry for vLLM & WarpGrid models
│   ├── install-gateway.sh             # Installs spark-gateway & spark-switch + systemd unit
│   ├── test-gateway.py                # 10-test offline fake-worker acceptance suite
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
    ├── render-showcase.py             # Reproduces all 5 synthetic screenshots offscreen
    ├── build-release-zip.sh           # Rebuilds dist/dgx-spark-toolkit-v1.0.0.zip + .sha256
    └── pii-audit.sh                   # Automated zero-PII & secret scanner for repo & ZIP
```

### Tool-by-Tool Summary

| Component | Tool | Scope | What It Does | Quickstart |
| --- | --- | --- | --- | --- |
| **Telemetry** | `telemetry/spark-telemetry.py` | 1x or 2x nodes | Live CLI & PyQt5 GUI for tok/s, MTP/DSpark, KV cache, Dual-Rail RoCE, combined RAM/GPU, `? Learn` overlays, Request Inspector & multi-page PDF export | `bash telemetry/install-telemetry.sh && spark-telemetry --gui` |
| **Telemetry** | `telemetry/node-mem-agent.py` | Node 2 | Zero-dependency Python HTTP reporter on the private DAC IP (`:4001/mem`) for combined 2-node RAM + GPU MHz/°C/W without SSH polling | Installed automatically via `install-telemetry.sh --peer` |
| **Gateway** | `gateway/spark-gateway.py` | Node 1 | OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) on-demand model switcher with coalesced cold starts, lease locking, idle auto-unload, `/metrics` passthrough & in-RAM tracing | `bash gateway/install-gateway.sh` |
| **Gateway** | `gateway/spark-switch` | Node 1 | Operator CLI to inspect status, switch/unload models cleanly, and arm/pause the idle timer | `spark-switch status` / `spark-switch use <model>` |
| **Cluster** | `cluster/optimize-cluster.sh` | Node 1 + 2 | Enables both ConnectX-7 Socket-Direct PCIe rails at `MTU 9000` over a single 200GbE QSFP112 DAC cable (with clean `rollback-dac`) | `sudo bash cluster/optimize-cluster.sh configure-dac --role node1` |
| **Cluster** | `cluster/dual-vllm.sh` | Node 1 + 2 | Launches TP=2 vLLM Docker across both Sparks with `VLLM_HOST_IP` DAC pinning, FP8 KV cache, MTP speculation, read-only API key mount & log retention | `bash cluster/dual-vllm.sh pull && bash cluster/dual-vllm.sh start` |
| **Cluster** | `cluster/warpgrid-model.sh` | 1x or 2x nodes | Managed systemd-run launcher for TP=1 and TP=2 WarpGrid EXL3 recipes with loopback-only auth | `bash cluster/warpgrid-model.sh start <model-id>` |
| **Diagnostics** | `diagnostics/spark-gpu-check` | 1x or 2x nodes | Verifies GB10 boost clocks (`>2200 MHz`) and detects sustained thermal/power throttling passively or via a 5-second FP32 SGEMM `--test` | `python3 diagnostics/spark-gpu-check --test` |
| **Diagnostics** | `diagnostics/bench-perf.py` | Any OpenAI URL | Runs a deterministic 1-cold + 3-warm streaming benchmark reporting TTFT, completion usage, and median warm `tok/s` | `python3 diagnostics/bench-perf.py --url http://127.0.0.1:4000` |
| **Diagnostics** | `diagnostics/lan-backup.sh` | Node 1 | Stops Open WebUI cleanly, creates an AES-256-CBC (`PBKDF2`, 600k iterations) encrypted backup of SQLite + config, restarts service, and verifies decryptability | `sudo bash diagnostics/lan-backup.sh backup` |
| **Diagnostics** | `diagnostics/verify-lan.py` | Node 1 | Audits strict TLS, port-binding isolation (`127.0.0.1` vs LAN `:443`), signup lockdown, RBAC cross-user isolation, and stream cancellation | `python3 diagnostics/verify-lan.py --url https://chat.local --ca root.crt --public-checks` |

---

## Quick Start (Unzip or Clone)

```bash
# Option A — Download & extract the release ZIP
unzip dgx-spark-toolkit-v1.0.0.zip
cd dgx-spark-toolkit

# Option B — Clone via Git
git clone https://github.com/InterconnectedSystems/dgx-spark-toolkit.git
cd dgx-spark-toolkit

# Optional: configure your cluster hostnames, DAC IPs & peer SSH key
mkdir -p ~/.config/dgx-spark-toolkit
cp config/cluster.env.example ~/.config/dgx-spark-toolkit/cluster.env

# Install the Telemetry GUI, CLI, SVG icon & Desktop shortcut
bash telemetry/install-telemetry.sh
spark-telemetry --gui
```

---

## Running Automated Tests & Audits

All unit tests run offline (no GPUs required):

```bash
python3 gateway/test-gateway.py       # 10/10 fake-worker gateway & live-trace acceptance tests
python3 diagnostics/test-gpu-check.py # GB10 clock & throttle band regression tests
bash scripts/pii-audit.sh             # Scans repo and release ZIP for secrets/PII
```

---

## Privacy & Security Posture

- **Loopback-by-default:** Inference backends (`:8000`) and `spark-gateway` (`:4000`) bind strictly to `127.0.0.1`. Inter-node traffic stays on your private point-to-point DAC subnet.
- **In-RAM-only request tracing:** Full prompts, reasoning traces, and tool arguments captured by `spark-gateway` live in a bounded in-memory ring buffer and are never persisted to disk unless you explicitly click **PDF**.
- **Zero phone-home:** No external analytics, telemetry endpoints, or cloud dependencies.

---

## License

Released under the [MIT License](LICENSE).
