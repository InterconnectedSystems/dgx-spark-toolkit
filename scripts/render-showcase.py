#!/usr/bin/env python3
"""Generate 100% synthetic, PII-free showcase screenshots for README.md.

Runs PyQt5 offscreen (QT_QPA_PLATFORM=offscreen) and drives telemetry/spark-telemetry.py
with realistic synthetic dual-node DGX Spark metrics, curves, and demo traces.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_DIR / "docs" / "screenshots"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_synthetic_rows() -> list[dict]:
    return [
        {
            "req_id": "req_demo_01",
            "time": "14:22:08",
            "model": "GLM-5.3-Flash",
            "endpoint": "/v1/chat/completions",
            "slot": 0,
            "prompt": 48240,
            "cached": 44280,
            "hit_pct": 91.8,
            "gen": 642,
            "ttft_ms": 112.0,
            "tps": 56.80,
            "prefill_tps": 2140.0,
            "total_s": 11.4,
            "mean_a": 3.46,
            "finish": "streaming",
            "turns": 6,
            "roles": {"system": 1, "user": 2, "assistant": 2, "tool": 1},
            "tools": 6,
            "params": {"temperature": 0.4, "top_p": 0.95, "max_tokens": 8192, "stream": True},
            "reasoning_chars": 620,
            "output_chars": 490,
            "live_phase": "tool_call",
            "live_tool": "run_roce_check",
            "live_snippet": '{"rails": ["rocep1s0f0", "roceP2p1s0f0"], "mtu": 9000, "verify_jumbo": true}',
            "prompt_topic": "Verify Dual-Rail RoCE MTU 9000 & TP=2 speeds",
            "prompt_full": "Verify both Socket-Direct RoCE rails are operating at MTU 9000 with zero errors and summarize expected dual-node throughput for FP4 inference.",
            "tool_calls": [
                {
                    "id": "call_demo_roce_01",
                    "name": "run_roce_check",
                    "arguments": json.dumps({
                        "rails": ["rocep1s0f0", "roceP2p1s0f0"],
                        "mtu": 9000,
                        "verify_jumbo": True,
                        "nodes": ["spark-node1", "spark-node2"],
                    }),
                }
            ],
            "available_tools": ["run_roce_check", "inspect_kv_cache", "bench_tokens", "read_config", "list_models", "export_report"],
            "reasoning_text": "Both ConnectX-7 PCIe functions (rocep1s0f0 and roceP2p1s0f0) share the single 200GbE QSFP112 DAC cable. I will call run_roce_check to verify MTU 9000 jumbo frames and zero packet discards across both rails.",
            "output_text": "Running the dual-rail RoCE check across spark-node1 and spark-node2 now.",
            "messages_trace": [
                {"role": "system", "content": "You are a helpful local AI infrastructure assistant running on a private dual-node DGX Spark cluster."},
                {"role": "user", "content": "Check our current model configuration and KV cache headroom."},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "inspect_kv_cache", "arguments": '{"port": 8000}'}]},
                {"role": "tool", "name": "inspect_kv_cache", "content": '{"kv_dtype": "fp8", "kv_cap_tokens": 1979838, "used_pct": 11.4}'},
                {"role": "assistant", "content": "FP8 KV cache has 1.98M token capacity (11.4% used, 0 preemptions)."},
                {"role": "user", "content": "Verify both Socket-Direct RoCE rails are operating at MTU 9000 with zero errors and summarize expected dual-node throughput for FP4 inference."},
            ],
        },
        {
            "req_id": "req_demo_02",
            "time": "14:20:41",
            "model": "GLM-5.3-Flash",
            "endpoint": "/v1/chat/completions",
            "slot": 0,
            "prompt": 32180,
            "cached": 29890,
            "hit_pct": 92.9,
            "gen": 418,
            "ttft_ms": 134.0,
            "tps": 61.40,
            "prefill_tps": 2280.0,
            "total_s": 6.94,
            "mean_a": 3.68,
            "finish": "stop",
            "turns": 4,
            "roles": {"system": 1, "user": 2, "assistant": 1},
            "tools": 6,
            "params": {"temperature": 0.2, "max_tokens": 4096, "stream": True},
            "reasoning_chars": 410,
            "output_chars": 1520,
            "prompt_topic": "Explain FP8 KV cache + MTP k=5 on 2x GB10",
            "prompt_full": "Explain why FP8 KV caching plus MTP k=5 speculative decoding yields both 750K context and 55+ tok/s on two GB10 nodes.",
            "tool_calls": [],
            "available_tools": ["run_roce_check", "inspect_kv_cache", "bench_tokens", "read_config", "list_models", "export_report"],
            "reasoning_text": "FP8 KV halves per-token cache memory compared to BF16 while MTP k=5 amortizes memory bandwidth across ~3.5 accepted tokens per forward pass.",
            "output_text": "1. FP8 KV cache doubles context capacity per GiB, unlocking ~1.98M pooled KV tokens across 2x 121.7 GiB unified memory nodes.\n2. MTP k=5 drafts 5 candidate tokens ahead and verifies them in parallel, averaging ~3.4–3.7 accepted tokens per GPU pass.\n3. Dual-Rail RoCE balances TP=2 all-reduce traffic across both 100G PCIe functions of a single 200G DAC.",
            "messages_trace": [
                {"role": "system", "content": "You are a concise GPU systems engineer."},
                {"role": "user", "content": "Explain why FP8 KV caching plus MTP k=5 speculative decoding yields both 750K context and 55+ tok/s on two GB10 nodes."},
            ],
        },
        {
            "req_id": "req_demo_03",
            "time": "14:18:15",
            "model": "GLM-5.3-Flash",
            "endpoint": "/v1/chat/completions",
            "slot": 0,
            "prompt": 24910,
            "cached": 22100,
            "hit_pct": 88.7,
            "gen": 295,
            "ttft_ms": 165.0,
            "tps": 58.20,
            "prefill_tps": 1960.0,
            "total_s": 5.23,
            "mean_a": 3.52,
            "finish": "tool_calls",
            "turns": 3,
            "roles": {"system": 1, "user": 1, "assistant": 1},
            "tools": 6,
            "params": {"temperature": 0.3, "stream": True},
            "reasoning_chars": 280,
            "output_chars": 0,
            "prompt_topic": "Run 3-iter warm tok/s benchmark on active slot",
            "prompt_full": "Run a controlled 3-iteration warm throughput benchmark on the active endpoint.",
            "tool_calls": [
                {
                    "id": "call_demo_bench_02",
                    "name": "bench_tokens",
                    "arguments": json.dumps({"iterations": 3, "max_tokens": 512, "temperature": 0}),
                }
            ],
            "available_tools": ["run_roce_check", "inspect_kv_cache", "bench_tokens", "read_config", "list_models", "export_report"],
            "reasoning_text": "Invoking bench_tokens with temperature=0 for deterministic warm tok/s measurements.",
            "output_text": "",
            "messages_trace": [
                {"role": "system", "content": "You are a helpful local AI infrastructure assistant."},
                {"role": "user", "content": "Run a controlled 3-iteration warm throughput benchmark on the active endpoint."},
            ],
        },
        {
            "req_id": "req_demo_04",
            "time": "14:15:02",
            "model": "GLM-5.3-Flash",
            "endpoint": "/v1/responses",
            "slot": 0,
            "prompt": 18420,
            "cached": 16790,
            "hit_pct": 91.2,
            "gen": 512,
            "ttft_ms": 142.0,
            "tps": 63.10,
            "prefill_tps": 2090.0,
            "total_s": 8.25,
            "mean_a": 3.74,
            "finish": "stop",
            "turns": 2,
            "roles": {"system": 1, "user": 1},
            "tools": 4,
            "params": {"temperature": 0.2, "reasoning_effort": "medium", "stream": True},
            "reasoning_chars": 490,
            "output_chars": 1780,
            "prompt_topic": "Generate loopback systemd unit for gateway",
            "prompt_full": "Generate a systemd user unit template for running an OpenAI-compatible gateway bound strictly to 127.0.0.1:4000.",
            "tool_calls": [],
            "available_tools": ["read_config", "list_models", "export_report", "bench_tokens"],
            "reasoning_text": "Using %h specifier keeps the systemd user unit portable across any username.",
            "output_text": "Here is a portable systemd user unit bound strictly to 127.0.0.1:4000 with Restart=on-failure.",
            "messages_trace": [
                {"role": "system", "content": "You are a Linux systems engineer."},
                {"role": "user", "content": "Generate a systemd user unit template for running an OpenAI-compatible gateway bound strictly to 127.0.0.1:4000."},
            ],
        },
        {
            "req_id": "req_demo_05",
            "time": "14:11:39",
            "model": "GLM-5.3-Flash",
            "endpoint": "/v1/chat/completions",
            "slot": 0,
            "prompt": 12650,
            "cached": 11420,
            "hit_pct": 90.3,
            "gen": 188,
            "ttft_ms": 98.0,
            "tps": 59.75,
            "prefill_tps": 2190.0,
            "total_s": 3.24,
            "mean_a": 3.55,
            "finish": "stop",
            "turns": 2,
            "roles": {"system": 1, "user": 1},
            "tools": 6,
            "params": {"temperature": 0.5, "stream": True},
            "reasoning_chars": 210,
            "output_chars": 640,
            "prompt_topic": "Check prefix cache hit rate & time saved",
            "prompt_full": "Check whether prefix caching is active and estimate prefill time saved this session.",
            "tool_calls": [],
            "available_tools": ["run_roce_check", "inspect_kv_cache", "bench_tokens", "read_config", "list_models", "export_report"],
            "reasoning_text": "Prefix cache hit rate is above 90%, saving several minutes of redundant prefill compute.",
            "output_text": "Prefix caching is active at 91.8% hit rate (~1,180 seconds of prefill compute saved).",
            "messages_trace": [],
        },
    ]


def make_synthetic_env() -> dict:
    s1 = {
        "host": "spark-node1",
        "gpu_name": "NVIDIA GB10",
        "driver": "595.112.07",
        "driver_cuda": "13.2",
        "host_cuda": "13.0.3",
        "nvcc": "13.0.88",
        "cudart": "13.0.96",
        "dgx_os": "7.6.0",
        "os": "Ubuntu 24.04.5 LTS",
        "kernel": "7.0.0-1028-nvidia",
        "docker": "29.6.2",
        "container_toolkit": "1.20.3",
        "rdma_core": "50.0",
        "python": "3.12.3",
        "warpgrid": "v0.11.1",
        "nccl_host": "2.28.9",
        "host_ml_packages": {},
        "docker_images": {
            "eugr/spark-vllm-b12x:latest": "c34501ebfa79",
            "ds41-fast:v0.20.0-sm121a-cuda135": "5ba09446b21b",
            "tensorfold-dsv41:tp2": "bc25ea728449",
            "m5f-plus:latest": "c2c04abff8a2",
        },
    }
    s2 = dict(s1, host="spark-node2")
    return {
        "collected_at": "2026-12-30 14:22:19 UTC",
        "active_model": "GLM-5.3-Flash",
        "active_runtime": "vllm",
        "nodes": {"s1": s1, "s2": s2},
        "runtimes": [
            {
                "family": "vllm",
                "label": "vLLM",
                "active": True,
                "active_model": "GLM-5.3-Flash",
                "models": ["GLM-5.3-Flash"],
                "deployment": "docker",
                "engine_version": "0.14.0",
                "cuda_version": "13.0.2",
                "cuda_note": "container toolkit",
                "arch": "sm_121a",
                "artifact": "eugr/spark-vllm-b12x:latest",
                "image_id": "c34501ebfa79",
                "s2_image_id": "c34501ebfa79",
                "nodes_sync": "match",
                "packages": {
                    "Engine": "vLLM 0.14.0",
                    "CUDA": "13.0.2",
                    "PyTorch": "2.13.0",
                    "Triton": "3.6.0",
                    "FlashInfer": "0.3.2",
                    "NCCL": "2.28.3",
                    "cuBLAS": "13.1.0.3",
                },
                "packages_pending": False,
            },
            {
                "family": "ds41-fast",
                "label": "ds41-fast",
                "active": False,
                "active_model": "",
                "models": ["DeepSeek-V4.1-Flash-1214-Lossless"],
                "deployment": "docker",
                "engine_version": "v0.20.0",
                "cuda_version": "13.5",
                "cuda_note": "bundled (/opt/ds41-cuda-lib)",
                "arch": "sm_121a",
                "artifact": "ds41-fast:v0.20.0-sm121a-cuda135",
                "image_id": "5ba09446b21b",
                "s2_image_id": "5ba09446b21b",
                "nodes_sync": "match",
                "packages": {
                    "Engine": "ds41-fast v0.20.0 (release-verified)",
                    "CUDA": "13.5 (bundled)",
                    "Runtime": "C++/CUDA (ds41-serve + libds41_fast.so)",
                    "Offload": "NVMe io_uring",
                    "Vision": "native",
                },
                "packages_pending": False,
            },
            {
                "family": "mia-dsv41",
                "label": "TensorFold",
                "active": False,
                "active_model": "",
                "models": ["DeepSeek-V4.1-Flash-1214"],
                "deployment": "docker",
                "engine_version": "v1.6.1",
                "cuda_version": "13.3.1",
                "cuda_note": "container forward-compat",
                "arch": "sm_121",
                "artifact": "tensorfold-dsv41:tp2",
                "image_id": "bc25ea728449",
                "s2_image_id": "bc25ea728449",
                "nodes_sync": "match",
                "packages": {
                    "Engine": "TensorFold v1.6.1 (zig-dsv41)",
                    "CUDA": "13.3.1",
                    "PyTorch": "2.13.0a0",
                    "NGC Base": "26.07",
                    "NCCL": "2.30.7",
                    "cuDNN": "9.24.0",
                    "TensorRT": "11.1.0",
                },
                "packages_pending": False,
            },
            {
                "family": "plusten-m5f",
                "label": "PlusTen m5f",
                "active": False,
                "active_model": "",
                "models": ["NemoChonk-Flash-422B"],
                "deployment": "docker",
                "engine_version": "v1.0.14",
                "cuda_version": "13.3.1",
                "cuda_note": "container forward-compat",
                "arch": "sm_121a",
                "artifact": "m5f-plus:latest",
                "image_id": "c2c04abff8a2",
                "s2_image_id": "c2c04abff8a2",
                "nodes_sync": "match",
                "packages": {
                    "Engine": "PlusTen m5f v1.0.14",
                    "CUDA": "13.3.1",
                    "PyTorch": "2.13.0a0",
                    "NCCL": "2.30.7",
                    "cuDNN": "9.24.0",
                    "CUTLASS DSL": "4.5.2",
                },
                "packages_pending": False,
            },
            {
                "family": "warpgrid",
                "label": "WarpGrid",
                "active": False,
                "active_model": "",
                "models": ["DeepSeek-V4.1-Flash", "Local-SingleNode-Model"],
                "deployment": "native",
                "engine_version": "v0.11.1",
                "cuda_version": "13.0.3",
                "cuda_note": "host toolkit",
                "arch": "sm_121a",
                "artifact": "~/.local/share/spark-guide-warpgrid/warpgrid",
                "image_id": "v0.11.1",
                "s2_image_id": "v0.11.1",
                "nodes_sync": "match",
                "packages": {
                    "Engine": "WarpGrid v0.11.1",
                    "CUDA": "13.0.3 (host /usr/local/cuda)",
                    "nvcc": "13.0.88",
                    "NCCL": "2.28.9",
                    "rdma-core": "50.0",
                },
                "packages_pending": False,
            },
        ],
        "drift": [],
        "notes": [
            {
                "severity": "info",
                "scope": "cuda_compat",
                "message": "Container bundled/forward-compat CUDA > driver max 13.2: ds41-fast (13.5), TensorFold (13.3.1), PlusTen m5f (13.3.1)",
            }
        ],
        "summary": {
            "driver": "595.112.07",
            "driver_cuda": "13.2",
            "host_cuda": "13.0.3",
            "nvcc": "13.0.88",
            "dgx_os": "7.6.0",
            "active_runtime": "vllm",
            "active_label": "vLLM",
            "active_engine_version": "0.14.0",
            "active_cuda": "13.0.2",
            "drift_count": 0,
            "drift_summary": "",
        },
    }


def make_synthetic_snap(rows: list[dict], step: int) -> dict:
    wave = math.sin(step * 0.24) * 5.2 + math.cos(step * 0.11) * 2.8
    live_tps = round(max(36.0, 56.2 + wave), 1)
    r0 = round(max(42.0, 68.5 + math.sin(step * 0.22) * 8.4), 1)
    r1 = round(max(42.0, 68.2 + math.sin(step * 0.22 + 0.08) * 8.1), 1)
    s1_t = round(66.5 + math.sin(step * 0.09) * 1.1, 1)
    s2_t = round(62.8 + math.cos(step * 0.08) * 1.0, 1)
    c1_u = round(max(12.0, min(54.0, 29.0 + math.sin(step * 0.19) * 7.5 + math.cos(step * 0.09) * 3.2)), 1)
    c2_u = round(max(8.0, min(42.0, 21.0 + math.cos(step * 0.17) * 5.5 + math.sin(step * 0.08) * 2.4)), 1)
    c1_t = round(78.4 + math.sin(step * 0.11) * 2.1, 1)
    c2_t = round(74.2 + math.cos(step * 0.10) * 1.8, 1)
    kv_tok = int(218_000 + math.sin(step * 0.12) * 9_500)
    env_data = make_synthetic_env()
    return {
        "host": "spark-node1",
        "timestamp": "14:22:19",
        "warpgrid": {
            "online": True,
            "endpoint": "http://127.0.0.1:8000",
            "engine": "vllm",
            "model": "GLM-5.3-Flash",
            "context_length": 750_000,
            "uptime_s": 11420 + step,
            "live_tps": live_tps,
            "decode_tps": 48.6,
            "prefill_tps": 2140.0,
            "itl_ms": 20.6,
            "ttft_p50_ms": 118.0,
            "ttft_avg_ms": 132.0,
            "queue_wait_ms": 0.4,
            "pending": 0,
            "prefix_hit_tokens": 1_840_000,
            "prompt_tokens_total": 2_004_200,
            "spec_mean_a": 3.46,
            "spec_accept_pct": 49.4,
            "spec_pos_rates": [73.4, 57.1, 46.2, 38.8, 33.5],
            "gen_tokens_total": 318_400 + step * 48,
            "active_slots": 1,
            "max_slots": 4,
            "kv_tokens": kv_tok,
            "kv_cap": 1_979_838,
            "kv_pct": round(kv_tok / 1_979_838 * 100.0, 1),
            "requests_total": 34,
            "preemptions": 0,
            "prefix_hit_pct": 91.8,
            "runtime": {"weight_format": "vLLM", "kv_format": "FP8 KV"},
        },
        "gpu": {"available": True, "util_pct": 96.0, "temp_c": s1_t, "power_w": 41.8, "clock_mhz": 2502.0, "pstate": "P0"},
        "cluster_gpu": {
            "s1": {"util_pct": 96.0, "temp_c": s1_t, "power_w": 41.8, "clock_mhz": 2502.0, "pstate": "P0"},
            "s2": {"util_pct": 96.0, "temp_c": s2_t, "power_w": 34.4, "clock_mhz": 2468.0, "pstate": "P0"},
            "total_power_w": 76.2,
            "tok_per_watt": round(live_tps / 76.2, 2),
            "s1_throttled": False,
            "s2_throttled": False,
        },
        "cpu": {"available": True, "util_pct": c1_u, "temp_c": c1_t, "cores": 20},
        "cluster_cpu": {
            "s1": {"available": True, "util_pct": c1_u, "temp_c": c1_t, "cores": 20},
            "s2": {"available": True, "util_pct": c2_u, "temp_c": c2_t, "cores": 20},
        },
        "memory": {
            "host": "spark-node1",
            "total_gib": 121.7,
            "used_gib": 115.8,
            "avail_gib": 5.9,
            "used_pct": 95.2,
            "swap_total_gib": 16.0,
            "swap_used_gib": 2.4,
            "swap_pct": 15.0,
        },
        "cluster_memory": {
            "node_count": 2,
            "s1": {"host": "spark-node1", "total_gib": 121.7, "used_gib": 115.8, "avail_gib": 5.9, "used_pct": 95.2, "swap_used_gib": 2.4},
            "s2": {"host": "spark-node2", "total_gib": 121.7, "used_gib": 112.6, "avail_gib": 9.1, "used_pct": 92.5, "swap_used_gib": 1.1},
            "combined": {"total_gib": 243.4, "used_gib": 228.4, "avail_gib": 15.0, "used_pct": 93.8, "swap_used_gib": 3.5},
        },
        "rdma": [
            {"dev": "rocep1s0f0", "active": True, "rate": "100 Gb/s", "rx_mbs": round(r0 / 2, 1), "tx_mbs": round(r0 / 2, 1), "errors": 0},
            {"dev": "roceP2p1s0f0", "active": True, "rate": "100 Gb/s", "rx_mbs": round(r1 / 2, 1), "tx_mbs": round(r1 / 2, 1), "errors": 0},
        ],
        "services": {
            "spark-gateway": "active",
            "vllm-glm53-fp4": "active",
            "open-webui": "active",
            "caddy": "active",
            "spark-node-mem": "active",
        },
        "queue_status": "All local model weights verified across Node 1 & Node 2.",
        "disk": {"free_tb": 1.94, "total_tb": 3.67, "used_pct": 47.1},
        "cluster_disk": {
            "s1": {"free_tb": 1.42, "total_tb": 3.67, "used_pct": 61.3},
            "s2": {"free_tb": 1.94, "total_tb": 3.67, "used_pct": 47.1},
        },
        "env": env_data,
        "prompt_stats": {
            "avg_prompt_tok": 42_600,
            "avg_gen_tok": 6_400,
            "prompt_computed_tok": 164_200,
            "prompt_cached_tok": 1_840_000,
            "prefill_saved_s": 918.4,
            "prefill_tps": 2140.0,
            "avg_prefill_s": 1.92,
            "avg_e2e_s": 84.5,
            "io_ratio": "6.7:1",
            "tool_calls": 48,
        },
        "gateway": {
            "online": True,
            "state": "loaded",
            "active_leases": 1,
            "active_model": "GLM-5.3-Flash",
            "idle_timeout_s": 900,
            "idle_remaining_s": 842,
            "models": [
                {"id": "GLM-5.3-Flash"},
                {"id": "DeepSeek-V4.1-Flash"},
                {"id": "Local-SingleNode-Model"},
            ],
        },
        "recent": rows,
    }


def _render_svg_to_png(svg: str, out_png: Path, target_w: int = 1520) -> Path:
    import re
    import shutil

    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome:
        m = re.search(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', svg)
        vb_w, vb_h = (int(math.ceil(float(m.group(1)))), int(math.ceil(float(m.group(2)))))
        with tempfile.TemporaryDirectory() as td:
            html_path = Path(td) / "tui.html"
            raw_png = Path(td) / "tui-raw.png"
            html_path.write_text(
                f'<!doctype html><html><head><meta charset="utf-8"><style>'
                f'html,body{{margin:0;padding:0;background:#0a0e14;overflow:hidden;}}'
                f'svg{{display:block;width:{vb_w}px;height:{vb_h}px;}}'
                f'</style></head><body>{svg}</body></html>',
                encoding="utf-8",
            )
            subprocess.check_call(
                [
                    chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
                    f"--window-size={vb_w},{vb_h}",
                    "--force-device-scale-factor=1",
                    "--hide-scrollbars",
                    f"--screenshot={raw_png}",
                    html_path.as_uri(),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            from PIL import Image
            im = Image.open(raw_png)
            target_h = int(round(im.height * (target_w / im.width)))
            im.resize((target_w, target_h), Image.Resampling.LANCZOS).save(out_png, optimize=True)
    else:
        import gi
        gi.require_version("GdkPixbuf", "2.0")
        from gi.repository import GdkPixbuf
        with tempfile.TemporaryDirectory() as td:
            svg_path = Path(td) / "tui.svg"
            svg_path.write_text(svg, encoding="utf-8")
            pb = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(svg_path), target_w, -1, True)
            pb.savev(str(out_png), "png", [], [])
    return out_png


def render_tui_overview(mod, rows: list[dict]) -> tuple[Path, Path]:
    """Render synthetic Interactive SSH TUI overview & [e] Stack/CUDA PNGs."""
    import io
    from rich.console import Console
    from rich.terminal_theme import TerminalTheme

    state = mod.TuiState(compact=False)
    snap = None
    for i in range(60):
        snap = make_synthetic_snap(rows, i)
        wg = snap["warpgrid"]
        wg["live_tps"] = 64.1 if i == 59 else round(max(14.0, 44.0 + math.sin(i * 0.34) * 16.0 + math.cos(i * 0.17) * 6.0), 1)
        u1 = 96.0 if i == 59 else round(max(32.0, min(99.0, 74.0 + math.sin(i * 0.31) * 20.0 + math.cos(i * 0.15) * 8.0)), 1)
        snap["gpu"]["util_pct"] = u1
        snap["cluster_gpu"]["s1"]["util_pct"] = u1
        r0 = 72.0 if i == 59 else round(max(16.0, 48.0 + math.sin(i * 0.32) * 26.0 + math.cos(i * 0.13) * 10.0), 1)
        snap["rdma"] = [
            {"dev": "rocep1s0f0", "active": True, "rate": "100 Gb/s", "rx_mbs": round(r0 / 2, 1), "tx_mbs": round(r0 / 2, 1), "errors": 0},
            {"dev": "roceP2p1s0f0", "active": True, "rate": "100 Gb/s", "rx_mbs": round(r0 / 2, 1), "tx_mbs": round(r0 / 2, 1), "errors": 0},
        ]
        state.record(snap)

    width = 186
    obsidian = TerminalTheme(
        background=(10, 14, 20),
        foreground=(226, 232, 240),
        normal=[
            (15, 23, 42),
            (239, 68, 68),
            (34, 197, 94),
            (245, 158, 11),
            (59, 130, 246),
            (192, 132, 252),
            (56, 189, 248),
            (203, 213, 225),
        ],
        bright=[
            (100, 116, 139),
            (248, 113, 113),
            (118, 185, 0),
            (251, 191, 36),
            (96, 165, 250),
            (216, 180, 254),
            (103, 232, 249),
            (248, 250, 252),
        ],
    )
    view = mod.build_rich_view(snap, state=state, width=width, height=44)
    console = Console(file=io.StringIO(), record=True, width=width, height=46, force_terminal=True, color_system="truecolor")
    console.print(view)
    svg = console.export_svg(title="spark-telemetry  —  ssh user@spark-node1", theme=obsidian)
    out_main = _render_svg_to_png(svg, OUT_DIR / "tui-overview.png", target_w=1520)

    state.env_data = snap["env"]
    state.mode = "env"
    env_view = mod.build_rich_view(snap, state=state, width=164, height=44)
    console2 = Console(file=io.StringIO(), record=True, width=164, height=44, force_terminal=True, color_system="truecolor")
    console2.print(env_view)
    svg2 = console2.export_svg(title="spark-telemetry --env  —  Cluster Stack, CUDA & Model Runtimes", theme=obsidian)
    out_env = _render_svg_to_png(svg2, OUT_DIR / "tui-stack-view.png", target_w=1520)
    return out_main, out_env


def main():
    spec = importlib.util.spec_from_file_location("spark_telemetry", str(REPO_DIR / "telemetry" / "spark-telemetry.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = make_synthetic_rows()
    if "--tui-only" in sys.argv:
        p1, p2 = render_tui_overview(mod, rows)
        print(f"Generated TUI screenshots: {p1.name} ({p1.stat().st_size:,} bytes), {p2.name} ({p2.stat().st_size:,} bytes)")
        return

    render_tui_overview(mod, rows)

    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QColor, QFont, QPainter, QPixmap
    from PyQt5.QtWidgets import QApplication

    class FakeCollector:
        hostname = "spark-node1"

        def sample(self):
            return make_synthetic_snap(make_synthetic_rows(), 59)

    col = FakeCollector()

    def fake_exec(self):
        win = [w for w in self.topLevelWidgets() if w.windowTitle().startswith("DGX Spark")][0]
        win.worker.stop()
        win.resize(1520, 920)
        win.setWindowTitle("DGX Spark Cluster Telemetry — spark-node1")

        # Populate 60 smooth synthetic points so every graph looks rich and live
        for i in range(60):
            win._on_update(make_synthetic_snap(rows, i))
        QApplication.processEvents()

        # 1. Dashboard Overview
        p_overview = OUT_DIR / "dashboard-overview.png"
        win.grab().save(str(p_overview))

        # 2. Learn Mode ON (all 12 ⓘ icons softly glowing)
        win.btn_learn.setChecked(True)
        win._learn_tick = 4
        win._pulse_learn_badges()
        QApplication.processEvents()
        p_learn = OUT_DIR / "dashboard-learn-mode.png"
        win.grab().save(str(p_learn))
        win.btn_learn.setChecked(False)
        QApplication.processEvents()

        # 3. Side-by-side Live Popover Guides (Decode Speed + Cluster GPUs & Power)
        dec_badge = next(b for b in win._info_badges if b.guide_key == "kpi_decode")
        win._show_metric_guide("kpi_decode", dec_badge)
        QApplication.processEvents()
        pix_dec = win._guide_popover.grab()
        win._guide_popover.close()

        gpu_badge = next(b for b in win._info_badges if b.guide_key == "kpi_gpu")
        win._show_metric_guide("kpi_gpu", gpu_badge)
        QApplication.processEvents()
        pix_gpu = win._guide_popover.grab()
        win._guide_popover.close()

        pad = 24
        cw = pix_dec.width() + pix_gpu.width() + pad * 3
        ch = max(pix_dec.height(), pix_gpu.height()) + pad * 2
        comp = QPixmap(cw, ch)
        comp.fill(QColor("#0a0e14"))
        p = QPainter(comp)
        p.drawPixmap(pad, pad + (ch - 2 * pad - pix_dec.height()) // 2, pix_dec)
        p.drawPixmap(pad * 2 + pix_dec.width(), pad + (ch - 2 * pad - pix_gpu.height()) // 2, pix_gpu)
        p.end()
        comp.save(str(OUT_DIR / "metric-guide-popover.png"))

        # 4. 4-Tab Request Inspector (showing synthetic prompt + pretty tool call JSON)
        # Instantiate dialog directly via _on_row_clicked equivalent without blocking exec_
        orig_exec_dlg = None
        from PyQt5.QtWidgets import QDialog
        orig_exec_dlg = QDialog.exec_

        def grab_dlg(dlg):
            dlg.show()
            QApplication.processEvents()
            dlg.grab().save(str(OUT_DIR / "request-inspector.png"))
            dlg.close()
            return 0

        QDialog.exec_ = grab_dlg
        win._on_row_clicked(0, 0)

        # 4b. 3-Tab Cluster Stack, CUDA & Model Runtime Versions Dialog
        def grab_stack_dlg(dlg):
            dlg.show()
            QApplication.processEvents()
            dlg.grab().save(str(OUT_DIR / "stack-env-dialog.png"))
            dlg.close()
            return 0

        QDialog.exec_ = grab_stack_dlg
        win._on_open_stack()
        QDialog.exec_ = orig_exec_dlg

        # 5. Multi-page PDF Report Preview (Page 1 + Page 2 side-by-side)
        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "demo-report.pdf"
            win._capture_to_pdf(
                str(pdf_path),
                captured_at="2026-12-25 14:22:19 UTC",
                frozen_rows=rows,
            )
            subprocess.check_call(
                ["pdftoppm", "-png", "-r", "125", "-f", "1", "-l", "2", str(pdf_path), str(Path(td) / "pg")]
            )
            pg1 = QPixmap(str(Path(td) / "pg-1.png"))
            pg2 = QPixmap(str(Path(td) / "pg-2.png"))
            pw_t = 760
            s1 = pg1.scaledToWidth(pw_t, Qt.SmoothTransformation)
            s2 = pg2.scaledToWidth(pw_t, Qt.SmoothTransformation)
            hdr_h = 34
            m = 20
            cw2 = s1.width() + s2.width() + m * 3
            ch2 = max(s1.height(), s2.height()) + m * 2 + hdr_h
            pdf_comp = QPixmap(cw2, ch2)
            pdf_comp.fill(QColor("#070b10"))
            pp = QPainter(pdf_comp)
            pp.setPen(QColor("#94a3b8"))
            pp.setFont(QFont("Sans Serif", 11, QFont.Bold))
            pp.drawText(m, m + 18, "PAGE 1 — Frozen Full-Layout Dashboard Snapshot")
            pp.drawText(m * 2 + s1.width(), m + 18, "PAGE 2+ — Paginated Expanded Inference & Tool-Call Report")
            pp.setPen(QColor("#263448"))
            pp.drawRect(m - 1, m + hdr_h - 1, s1.width() + 1, s1.height() + 1)
            pp.drawPixmap(m, m + hdr_h, s1)
            pp.drawRect(m * 2 + s1.width() - 1, m + hdr_h - 1, s2.width() + 1, s2.height() + 1)
            pp.drawPixmap(m * 2 + s1.width(), m + hdr_h, s2)
            pp.end()
            pdf_comp.save(str(OUT_DIR / "pdf-report-preview.png"))

        win.close()
        return 0

    QApplication.exec_ = fake_exec
    mod.run_gui(col, 1.0)
    print("Generated showcase screenshots:")
    for png in sorted(OUT_DIR.glob("*.png")):
        print(f"  {png.name} ({png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
