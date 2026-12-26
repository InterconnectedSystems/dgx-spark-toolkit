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
            "prompt_topic": "Verify Dual-Rail RoCE jumbo frames and tensor-parallel throughput",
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
            "prompt_full": "Check whether prefix caching is active and estimate prefill time saved this session.",
            "tool_calls": [],
            "available_tools": ["run_roce_check", "inspect_kv_cache", "bench_tokens", "read_config", "list_models", "export_report"],
            "reasoning_text": "Prefix cache hit rate is above 90%, saving several minutes of redundant prefill compute.",
            "output_text": "Prefix caching is active at 91.8% hit rate (~1,180 seconds of prefill compute saved).",
            "messages_trace": [],
        },
    ]


def make_synthetic_snap(rows: list[dict], step: int) -> dict:
    wave = math.sin(step * 0.24) * 5.2 + math.cos(step * 0.11) * 2.8
    live_tps = round(max(36.0, 56.2 + wave), 1)
    r0 = round(max(42.0, 68.5 + math.sin(step * 0.22) * 8.4), 1)
    r1 = round(max(42.0, 68.2 + math.sin(step * 0.22 + 0.08) * 8.1), 1)
    s1_t = round(66.5 + math.sin(step * 0.09) * 1.1, 1)
    s2_t = round(62.8 + math.cos(step * 0.08) * 1.0, 1)
    kv_tok = int(218_000 + math.sin(step * 0.12) * 9_500)
    return {
        "host": "spark-node1",
        "timestamp": "14:22:19",
        "warpgrid": {
            "online": True,
            "endpoint": "http://127.0.0.1:8000",
            "engine": "vllm",
            "model": "GLM-5.3-Flash",
            "uptime_s": 11420 + step,
            "live_tps": live_tps,
            "decode_tps": 48.6,
            "prefill_tps": 2140.0,
            "itl_ms": 20.6,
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
            {"dev": "rocep1s0f0", "active": True, "rx_mbs": round(r0 / 2, 1), "tx_mbs": round(r0 / 2, 1), "errors": 0},
            {"dev": "roceP2p1s0f0", "active": True, "rx_mbs": round(r1 / 2, 1), "tx_mbs": round(r1 / 2, 1), "errors": 0},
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
            "state": "loaded",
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


def main():
    spec = importlib.util.spec_from_file_location("spark_telemetry", str(REPO_DIR / "telemetry" / "spark-telemetry.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QColor, QFont, QPainter, QPixmap
    from PyQt5.QtWidgets import QApplication

    class FakeCollector:
        hostname = "spark-node1"

        def sample(self):
            return make_synthetic_snap(make_synthetic_rows(), 59)

    rows = make_synthetic_rows()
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
