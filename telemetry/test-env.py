#!/usr/bin/env python3
"""Offline unit tests for telemetry/spark_env.py and spark-telemetry.py stack/CUDA views."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

TELEM_DIR = Path(__file__).resolve().parent
if str(TELEM_DIR) not in sys.path:
    sys.path.insert(0, str(TELEM_DIR))

import spark_env


def _load_telemetry_module():
    spec = importlib.util.spec_from_file_location("spark_telemetry_mod", str(TELEM_DIR / "spark-telemetry.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_nvidia_smi_header():
    sample = """
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.112.07             Driver Version: 595.112.07     CUDA Version: 13.2     |
+-----------------------------------------+------------------------+----------------------+
"""
    drv, cuda = spark_env.parse_nvidia_smi_header(sample)
    assert drv == "595.112.07", f"Unexpected driver: {drv}"
    assert cuda == "13.2", f"Unexpected driver CUDA: {cuda}"
    print("PASS 1: parse_nvidia_smi_header")


def test_parse_cuda_version_json():
    data = {
        "cuda": {"name": "CUDA SDK", "version": "13.0.3"},
        "cuda_crt": {"name": "CUDA crt", "version": "13.0.88"},
        "cuda_cudart": {"name": "CUDA Runtime", "version": "13.0.96"},
    }
    parsed = spark_env.parse_cuda_version_json(data)
    assert parsed["host_cuda"] == "13.0.3"
    assert parsed["nvcc"] == "13.0.88"
    assert parsed["cudart"] == "13.0.96"
    print("PASS 2: parse_cuda_version_json")


def test_parse_docker_image_metadata():
    tf_meta = {
        "env": {
            "CUDA_VERSION": "13.3.1.008",
            "PYTORCH_VERSION": "2.13.0a0+9186a08",
            "NVIDIA_PYTORCH_VERSION": "26.07",
            "NCCL_VERSION": "2.30.7",
            "CUDNN_VERSION": "9.24.0.43",
            "TRT_VERSION": "11.1.0.106",
            "MAXSMVER": "121",
        },
        "labels": {},
    }
    parsed = spark_env.parse_docker_image_metadata(tf_meta)
    assert parsed["CUDA"] == "13.3.1.008"
    assert parsed["PyTorch"] == "2.13.0a0+9186a08"
    assert parsed["NCCL"] == "2.30.7"
    assert parsed["cuDNN"] == "9.24.0.43"
    assert parsed["TensorRT"] == "11.1.0.106"
    assert parsed["_arch"] == "sm_121"

    ds_meta = {"env": {}, "labels": {"ds41.cuda_variant": "135"}}
    ds_parsed = spark_env.parse_docker_image_metadata(ds_meta)
    assert ds_parsed["CUDA"] == "13.5", f"Expected 13.5, got {ds_parsed}"
    print("PASS 3: parse_docker_image_metadata")


def test_canonical_family_inference():
    assert spark_env._canonical_family("warpgrid-tp2") == "warpgrid"
    assert spark_env._canonical_family("vllm-glm53") == "vllm"
    assert spark_env._canonical_family("", {"id": "DeepSeek-V4.1-Flash-1214-Lossless", "port": 8199}) == "ds41-fast"
    assert spark_env._canonical_family("", {"id": "DeepSeek-V4.1-Flash-1214", "port": 8888}) == "mia-dsv41"
    assert spark_env._canonical_family("", {"id": "NemoChonk-Flash-422B", "port": 8889}) == "plusten-m5f"
    assert spark_env._canonical_family("", {"id": "GLM-5.3-Flash", "port": 8000}) == "vllm"
    assert spark_env._canonical_family("", {"id": "DeepSeek-V4.1-Flash", "port": 8000}) == "warpgrid"
    print("PASS 4: canonical_family inference")


def test_drift_and_compat_notes():
    s1 = {
        "host": "node-1",
        "driver": "595.112.07",
        "driver_cuda": "13.2",
        "host_cuda": "13.0.3",
        "dgx_os": "7.6.0",
        "kernel": "7.0.0-1028-nvidia",
        "warpgrid": "v0.11.1",
    }
    s2_ok = dict(s1, host="node-2")
    rts = [
        {"family": "ds41-fast", "label": "ds41-fast", "cuda_version": "13.5", "nodes_sync": "match", "image_id": "aaa", "s2_image_id": "aaa"},
        {"family": "warpgrid", "label": "WarpGrid", "cuda_version": "13.0.3", "nodes_sync": "match", "image_id": "v0.11.1", "s2_image_id": "v0.11.1"},
    ]
    drift, notes = spark_env.compute_cluster_drift(s1, s2_ok, rts)
    assert drift == [], f"Expected 0 drift, got {drift}"
    assert len(notes) == 1 and "13.5" in notes[0]["message"]

    s2_bad = dict(s2_ok, driver="590.48.01")
    rts_bad = [dict(rts[0], nodes_sync="drift", s2_image_id="bbb")]
    drift2, _ = spark_env.compute_cluster_drift(s1, s2_bad, rts_bad)
    scopes = {d["scope"] for d in drift2}
    assert "driver" in scopes and "runtime:ds41-fast" in scopes, f"Expected driver + runtime drift, got {drift2}"
    print("PASS 5: compute_cluster_drift & compat notes")


def test_idle_gate_blocks_image_probe():
    called = {"n": 0}
    orig = spark_env._run_docker

    def _boom(*args, **kwargs):
        called["n"] += 1
        return -1, ""

    try:
        spark_env._run_docker = _boom
        ok = spark_env._schedule_idle_image_pkg_probe("vllm/vllm-openai:latest", "deadbeef1234", is_idle_fn=lambda: False)
        assert ok is False
        assert called["n"] == 0
    finally:
        spark_env._run_docker = orig
    print("PASS 6: idle gate blocks image probe during active leases")


def test_tui_env_view_and_oneliner():
    tel = _load_telemetry_module()
    fake_env = {
        "collected_at": "2026-12-30 22:15:00 EST",
        "active_model": "DeepSeek-V4.1-Flash-1214-Lossless",
        "active_runtime": "ds41-fast",
        "nodes": {
            "s1": {
                "host": "node-1",
                "gpu_name": "NVIDIA GB10",
                "driver": "595.112.07",
                "driver_cuda": "13.2",
                "host_cuda": "13.0.3",
                "nvcc": "13.0.88",
                "cudart": "13.0.96",
                "dgx_os": "7.6.0",
                "kernel": "7.0.0-1028-nvidia",
                "docker": "29.6.2",
                "container_toolkit": "1.20.3",
                "rdma_core": "50.0",
                "warpgrid": "v0.11.1",
                "nccl_host": "2.28.9",
                "python": "3.12.3",
            },
            "s2": {
                "host": "node-2",
                "gpu_name": "NVIDIA GB10",
                "driver": "595.112.07",
                "driver_cuda": "13.2",
                "host_cuda": "13.0.3",
                "nvcc": "13.0.88",
                "cudart": "13.0.96",
                "dgx_os": "7.6.0",
                "kernel": "7.0.0-1028-nvidia",
                "docker": "29.6.2",
                "container_toolkit": "1.20.3",
                "rdma_core": "50.0",
                "warpgrid": "v0.11.1",
                "nccl_host": "2.28.9",
                "python": "3.12.3",
            },
        },
        "runtimes": [
            {
                "family": "ds41-fast",
                "label": "ds41-fast",
                "active": True,
                "models": ["DeepSeek-V4.1-Flash-1214-Lossless"],
                "engine_version": "v0.20.0",
                "cuda_version": "13.5",
                "cuda_note": "bundled",
                "nodes_sync": "match",
                "packages": {"Engine": "ds41-fast v0.20.0", "CUDA": "13.5", "Offload": "NVMe io_uring"},
                "packages_pending": False,
            },
            {
                "family": "mia-dsv41",
                "label": "TensorFold",
                "active": False,
                "models": ["DeepSeek-V4.1-Flash-1214"],
                "engine_version": "v1.6.1",
                "cuda_version": "13.3.1",
                "cuda_note": "forward-compat",
                "nodes_sync": "match",
                "packages": {"PyTorch": "2.13.0a0", "NCCL": "2.30.7", "cuDNN": "9.24.0"},
                "packages_pending": False,
            },
        ],
        "drift": [],
        "notes": [],
        "summary": {
            "driver": "595.112.07",
            "driver_cuda": "13.2",
            "host_cuda": "13.0.3",
            "active_label": "ds41-fast",
            "active_engine_version": "v0.20.0",
            "active_cuda": "13.5",
            "drift_count": 0,
        },
    }
    line, drift_cnt = tel._format_env_oneliner(fake_env)
    assert "Driver 595.112.07" in line and "CUDA drv 13.2 / host 13.0.3" in line and "CUDA 13.5" in line
    assert drift_cnt == 0

    from rich.console import Console
    for w in (80, 140):
        c = Console(record=True, width=w)
        c.print(tel._build_env_view({"env": fake_env, "timestamp": "22:15:00"}, state=None, width=w))
        txt = c.export_text()
        assert "595.112.07" in txt and "ds41-fast" in txt and "TensorFold" in txt and "N1↔N2 IN SYNC" in txt
        for tok in ("e", "CUDA/Stack", "m", "Switch Model", "q", "Quit"):
            assert tok in txt, f"Missing legend token {tok!r} in env view"

    c_leg = Console(record=True, width=120)
    c_leg.print(tel._build_key_legend([
        ("↑/↓", "Select Req", "cyan"),
        ("Enter", "Inspect Prompt", "cyan"),
        ("m", "Switch Model", "yellow"),
        ("e", "CUDA/Stack", "bright_cyan"),
        ("c", "Compact View", "cyan"),
        ("p", "Pause", "cyan"),
        ("r", "Refresh", "cyan"),
        ("q", "Quit", "red"),
    ]))
    leg_txt = c_leg.export_text()
    for expected in ("↑/↓", "Enter", " m ", " e ", " c ", " p ", " r ", " q ", "CUDA/Stack", "Switch Model"):
        assert expected in leg_txt, f"Missing key legend token {expected!r} in: {leg_txt!r}"
    print("PASS 7: TUI _build_env_view (80 & 140 cols), keycap legend, and _format_env_oneliner")


def test_cpu_tracker_and_temp_reader():
    tr = spark_env.CpuUsageTracker()
    assert tr.sample_pct("cpu  100 0 100 800 0 0 0 0 0 0") is None
    assert tr.sample_pct("cpu  250 0 200 1550 0 0 0 0 0 0") == 25.0
    assert tr.sample_pct("cpu  250 0 200 1550 0 0 0 0 0 0") == 25.0

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "t1"
        p2 = Path(td) / "t2"
        p1.write_text("68500\n", encoding="utf-8")
        p2.write_text("84200\n", encoding="utf-8")
        assert spark_env.read_cpu_temp_c((p1, p2)) == 84.2

    live_cpu = spark_env.read_local_cpu(spark_env.CpuUsageTracker())
    assert isinstance(live_cpu, dict) and "available" in live_cpu

    tel = _load_telemetry_module()
    tr2 = spark_env.CpuUsageTracker()
    sample_out1 = "NVIDIA GB10, 91, 68, 47.0, 2496, P0\n---CPU---\ncpu  100 0 100 800 0 0 0 0 0 0\n68000\n85200\n"
    sample_out2 = "NVIDIA GB10, 92, 69, 47.5, 2496, P0\n---CPU---\ncpu  250 0 200 1550 0 0 0 0 0 0\n68100\n85600\n"
    g1, c1 = tel.TelemetryCollector._parse_peer_s1_vitals(sample_out1, tr2)
    assert g1["util_pct"] == 91.0 and c1["temp_c"] == 85.2 and c1["_need_delta"] is True
    g2, c2 = tel.TelemetryCollector._parse_peer_s1_vitals(sample_out2, tr2)
    assert g2["util_pct"] == 92.0 and c2["util_pct"] == 25.0 and c2["temp_c"] == 85.6 and c2["_need_delta"] is False
    assert tel.TuiState().compact_override is True
    assert tel.TuiState(compact=False).compact_override is False
    now_ts = 1_800_000_000.0
    assert tel._resolve_engine_uptime(123.0, True, {}, {"state": "loaded", "last_transition_ts": now_ts - 999}, now_ts=now_ts) == 123.0
    assert tel._resolve_engine_uptime(0.0, True, {"process_start_time_seconds": now_ts - 450}, {}, now_ts=now_ts) == 450.0
    assert tel._resolve_engine_uptime(0.0, True, {}, {"state": "loaded", "last_transition_ts": now_ts - 3665}, now_ts=now_ts) == 3665.0
    assert tel._resolve_engine_uptime(0.0, True, {}, {"state": "unloaded", "last_transition_ts": now_ts - 3665}, now_ts=now_ts) == 0.0
    assert tel._resolve_engine_uptime(50.0, False, {}, {"state": "loaded", "last_transition_ts": now_ts - 3665}, now_ts=now_ts) == 0.0
    assert tel.fmt_uptime(0.0) == "--"
    assert tel.fmt_uptime(3665.0) == "01h 01m 05s"
    print("PASS 8: CpuUsageTracker, peer S1 vitals parser, uptime resolver, and default compact TUI verified")


def test_tui_pdf_export_and_button():
    import tempfile
    from datetime import datetime
    from rich.console import Console

    tel = _load_telemetry_module()
    fake_snap = {
        "host": "node-1",
        "timestamp": "16:25:00",
        "warpgrid": {
            "online": True,
            "endpoint": "http://127.0.0.1:4000",
            "model": "DeepSeek-V4.1-Flash-1214-Lossless",
            "engine": "ds41fast",
            "context_length": 1048576,
            "uptime_s": 3665.0,
            "decode_tps": 54.2,
            "live_tps": 58.6,
            "prefill_tps": 2850.0,
            "itl_ms": 17.1,
            "ttft_p50_ms": 420.0,
            "ttft_avg_ms": 480.0,
            "queue_wait_ms": 0.0,
            "active_slots": 1,
            "max_slots": 4,
            "pending": 0,
            "requests_total": 12,
            "preemptions": 0,
            "kv_pct": 18.5,
            "kv_tokens": 194000,
            "kv_cap": 1048576,
            "spec_mean_a": 3.45,
            "spec_accept_pct": 78.2,
            "spec_pos_rates": [92.0, 81.0, 68.0, 52.0],
            "prefix_hit_pct": 84.0,
            "prefix_hit_tokens": 120000,
            "prompt_tokens_total": 142850,
            "gen_tokens_total": 8420,
            "runtime": {"engine": "ds41fast", "weight_format": "ds41-fast Lossless (NVMe)", "kv_format": "VMM KV Pool"},
        },
        "gpu": {"available": True, "name": "NVIDIA GB10", "util_pct": 94.0, "temp_c": 71.0, "power_w": 52.5, "clock_mhz": 2480.0, "pstate": "P0"},
        "cluster_gpu": {
            "s1": {"util_pct": 94.0, "temp_c": 71.0, "power_w": 52.5, "clock_mhz": 2480.0},
            "s2": {"util_pct": 92.0, "temp_c": 69.0, "power_w": 51.2, "clock_mhz": 2475.0},
            "total_power_w": 103.7,
            "tok_per_watt": 0.56,
            "s1_throttled": False,
            "s2_throttled": False,
        },
        "cpu": {"available": True, "util_pct": 18.0, "temp_c": 58.0},
        "cluster_cpu": {
            "s1": {"available": True, "util_pct": 18.0, "temp_c": 58.0},
            "s2": {"available": True, "util_pct": 15.0, "temp_c": 56.0},
        },
        "memory": {"used_gib": 96.4, "total_gib": 121.7, "avail_gib": 25.3, "used_pct": 79.2, "swap_used_gib": 0.0, "swap_total_gib": 0.0, "swap_pct": 0.0},
        "cluster_memory": {
            "s1": {"used_gib": 96.4, "total_gib": 121.7, "avail_gib": 25.3, "used_pct": 79.2},
            "s2": {"used_gib": 94.1, "total_gib": 121.7, "avail_gib": 27.6, "used_pct": 77.3},
            "combined": {"used_gib": 190.5, "total_gib": 243.4, "avail_gib": 52.9, "used_pct": 78.3, "swap_used_gib": 0.0, "swap_total_gib": 0.0, "swap_pct": 0.0},
        },
        "disk": {"free_tb": 1.32, "total_tb": 3.64, "used_pct": 63.7},
        "cluster_disk": {
            "s1": {"free_tb": 1.32, "total_tb": 3.64, "used_pct": 63.7},
            "s2": {"free_tb": 2.04, "total_tb": 3.64, "used_pct": 44.0},
        },
        "rdma": [
            {"dev": "rocep1s0f0", "active": True, "rate": "200 Gb/sec", "rx_mbs": 1420.5, "tx_mbs": 1390.2, "errors": 0},
            {"dev": "roceP2p1s0f0", "active": True, "rate": "200 Gb/sec", "rx_mbs": 1380.1, "tx_mbs": 1405.8, "errors": 0},
        ],
        "services": {"spark-gateway": "active", "caddy": "active"},
        "queue_status": "Idle",
        "gateway": {"state": "loaded", "active_model": "DeepSeek-V4.1-Flash-1214-Lossless", "active_leases": 1, "models": [{"id": "DeepSeek-V4.1-Flash-1214-Lossless"}]},
        "prompt_stats": {"avg_prompt_tok": 11900, "avg_gen_tok": 702, "prompt_computed_tok": 22850, "prompt_cached_tok": 120000, "prefill_saved_s": 42.1, "prefill_tps": 2850.0, "avg_prefill_s": 0.42, "avg_e2e_s": 13.4, "io_ratio": "17:1", "tool_calls": 2},
        "recent": [
            {
                "req_id": "req-test-001",
                "time": "16:24:55",
                "slot": 0,
                "model": "DeepSeek-V4.1-Flash-1214-Lossless",
                "endpoint": "/v1/chat/completions",
                "prompt": 4096,
                "cached": 3584,
                "hit_pct": 87.5,
                "gen": 256,
                "ttft_ms": 380.0,
                "tps": 56.4,
                "prefill_tps": 2810.0,
                "total_s": 4.92,
                "mean_a": 3.5,
                "turns": 2,
                "tools": 1,
                "finish": "stop",
                "prompt_topic": "Verify TUI headless PDF export",
                "prompt_full": "Verify that pressing s in the TUI exports the exact GUI multi-page PDF.",
                "reasoning_text": "Checking Page 1 dashboard snapshot and Page 2 expanded trace card.",
                "reasoning_chars": 64,
                "output_text": "Headless offscreen PDF export verified cleanly.",
                "output_chars": 47,
                "tool_calls": [{"id": "call_1", "name": "verify_pdf", "arguments": "{\"pages\": 2}"}],
                "available_tools": ["verify_pdf"],
            }
        ],
    }

    st = tel.TuiState(compact=True)
    for delta in (0.0, 2.5, 4.0):
        s_copy = dict(fake_snap)
        s_copy["warpgrid"] = dict(fake_snap["warpgrid"], live_tps=54.0 + delta)
        st.record(s_copy)
    assert len(st.graph_hist) == 3
    assert st.graph_hist[-1]["tps"][0] == 58.0
    assert len(st.graph_hist[-1]["gpu"]) == 8

    c = Console(record=True, width=160)
    c.print(tel.build_rich_view(fake_snap, state=st, width=160, height=45))
    txt = c.export_text()
    for tok in (" s ", "Save PDF", " p ", "Pause", " q ", "Quit"):
        assert tok in txt, f"Missing bottom legend token {tok!r} in main TUI view"

    st.pdf_busy = True
    c_busy = Console(record=True, width=160)
    c_busy.print(tel.build_rich_view(fake_snap, state=st, width=160, height=45))
    txt_busy = c_busy.export_text()
    assert "Saving…" in txt_busy and "Exporting GUI-style PDF report" in txt_busy
    st.pdf_busy = False

    with tempfile.TemporaryDirectory() as td:
        p_def, cap_ts = tel._default_pdf_path(fake_snap, now_dt=datetime(2027, 1, 1, 16, 30, 0), out_dir=Path(td))
        assert p_def.endswith("spark-telemetry-DeepSeek-V4.1-Flash-1214-Lossless-20270101-163000.pdf")
        assert "2027-01-01 16:30:00" in cap_ts

        ok, res = tel._export_pdf_via_subprocess(
            fake_snap,
            p_def,
            history=list(st.graph_hist),
            rows=fake_snap["recent"],
            captured_at=cap_ts,
            hostname=fake_snap["host"],
        )
        assert ok, f"Offscreen PDF subprocess failed: {res}"
        pdf_bytes = Path(res).read_bytes()
        assert pdf_bytes.startswith(b"%PDF-"), "Output is not a valid PDF header"
        assert len(pdf_bytes) > 15_000, f"PDF suspiciously small: {len(pdf_bytes)} bytes"
        assert pdf_bytes.count(b"/Type /Page") >= 2, "Expected multi-page PDF (Page 1 dashboard + Page 2 trace)"
    print("PASS 9: TUI 's Save PDF' bottom button, graph_hist, and headless multi-page PDF worker verified")


def main():
    test_parse_nvidia_smi_header()
    test_parse_cuda_version_json()
    test_parse_docker_image_metadata()
    test_canonical_family_inference()
    test_drift_and_compat_notes()
    test_idle_gate_blocks_image_probe()
    test_tui_env_view_and_oneliner()
    test_cpu_tracker_and_temp_reader()
    test_tui_pdf_export_and_button()
    print("PASS all spark_env & telemetry stack unit tests (9/9).")


if __name__ == "__main__":
    main()
