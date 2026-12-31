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


def main():
    test_parse_nvidia_smi_header()
    test_parse_cuda_version_json()
    test_parse_docker_image_metadata()
    test_canonical_family_inference()
    test_drift_and_compat_notes()
    test_idle_gate_blocks_image_probe()
    test_tui_env_view_and_oneliner()
    test_cpu_tracker_and_temp_reader()
    print("PASS all spark_env & telemetry stack unit tests (8/8).")


if __name__ == "__main__":
    main()
