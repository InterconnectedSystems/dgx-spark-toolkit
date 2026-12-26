#!/usr/bin/env python3
"""DGX Spark Cluster Telemetry — CLI (Rich) and Desktop GUI (PyQt5).

Works across single-node and dual-node DGX Spark clusters (and Linux/macOS/Windows):
  - Auto-connects to your inference engine at http://127.0.0.1:8000 (Node 1) or
    http://127.0.0.1:4000 (spark-gateway / Node 2 via private DAC reverse tunnel).
  - Supports vLLM, WarpGrid, llama.cpp, SGLang, and generic OpenAI endpoints.
  - Never prints or logs API keys or user chat prompts.

Usage:
  spark-telemetry            # Live Rich terminal dashboard (default in terminal)
  spark-telemetry --once     # One-shot terminal summary
  spark-telemetry --json     # JSON snapshot
  spark-telemetry --gui      # Launch PyQt5 desktop GUI with live graphs
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

KEY_FILE = Path.home() / ".config/spark-local/inference.key"
QUEUE_STATUS_FILE = Path.home() / ".local/state/spark-queue/status"
DEFAULT_URLS = [
    os.environ.get("SPARK_TELEMETRY_URL", "").strip(),
    "http://127.0.0.1:8000",
    "http://127.0.0.1:4000",
]

REQ_RE = re.compile(
    r"^(?P<ts>\w+\s+\d+\s+\d+:\d+:\d+).*?\[warpgrid\]\s+req\s+"
    r"slot=(?P<slot>\d+)\s+prompt=(?P<prompt>\d+)\s+cached=(?P<cached>\d+)\s+"
    r"gen=(?P<gen>\d+)\s+ttft=(?P<ttft>[0-9.]+)ms\s+tps=(?P<tps>[0-9.]+)\s+"
    r"spec=(?P<spec>\S+?)\(mean_a=(?P<mean_a>[0-9.]+)\).*?finish=(?P<finish>\S+)"
)
VLLM_ENG_RE = re.compile(
    r"INFO\s+(?P<md>\d{2}-\d{2})\s+(?P<hms>\d{2}:\d{2}:\d{2})\s+\[loggers\.py:\d+\]\s+"
    r"Engine \d+:\s+Avg prompt throughput:\s+(?P<ptps>[0-9.]+)\s+tokens/s,\s+"
    r"Avg generation throughput:\s+(?P<gtps>[0-9.]+)\s+tokens/s,\s+"
    r"Running:\s+(?P<run>\d+)\s+reqs,\s+Waiting:\s+(?P<wait>\d+)\s+reqs,\s+"
    r"GPU KV cache usage:\s+(?P<kv>[0-9.]+)%,\s+Prefix cache hit rate:\s+(?P<hit>[0-9.]+)%"
)
VLLM_SPEC_RE = re.compile(
    r"SpecDecoding metrics:\s+Mean acceptance length:\s+(?P<mean_a>[0-9.]+),.*?"
    r"Avg Draft acceptance rate:\s+(?P<acc>[0-9.]+)%"
)


def _utc_hms_to_local(md: str, hms: str) -> str:
    try:
        from datetime import timezone
        yr = datetime.now(timezone.utc).year
        dt = datetime.strptime(f"{yr}-{md} {hms}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime("%H:%M:%S")
    except Exception:
        return hms


def _discover_inference_container() -> str | None:
    """Auto-discover any running inference container (vLLM, llama.cpp, SGLang, Ollama)."""
    for cmd in (
        ["docker", "ps", "--format", "{{.Names}}"],
        ["sg", "docker", "-c", "docker ps --format '{{.Names}}'"],
    ):
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=1.5)
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    name = line.strip()
                    if name and any(tok in name.lower() for tok in ("vllm", "llama", "sglang", "ollama")):
                        return name
                return None
        except Exception:
            continue
    return None


def _fetch_vllm_recent_logs(container: str | None = None) -> list[dict]:
    ctr = container or _discover_inference_container()
    if not ctr:
        return []
    out = ""
    for cmd in (
        ["docker", "logs", "--tail", "260", ctr],
        ["sg", "docker", "-c", f"docker logs --tail 260 {ctr}"],
    ):
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=2.5)
            if proc.returncode == 0 and proc.stdout:
                out = proc.stdout
                break
        except Exception:
            continue
    if not out:
        return []
    rows: list[dict] = []
    for ln in out.splitlines():
        em = VLLM_ENG_RE.search(ln)
        if em:
            gtps = float(em.group("gtps"))
            ptps = float(em.group("ptps"))
            run = int(em.group("run"))
            if gtps <= 0.0 and ptps <= 0.0 and run == 0:
                continue
            rows.append({
                "time": _utc_hms_to_local(em.group("md"), em.group("hms")),
                "slot": run,
                "prompt": 0,
                "cached": 0,
                "prompt_label": f"KV {float(em.group('kv')):.1f}% · Hit {float(em.group('hit')):.1f}%",
                "gen": int(round(gtps * 10.0)),
                "ttft_ms": 0.0,
                "ttft_label": f"{ptps:.0f} p/s" if ptps > 0.5 else "—",
                "tps": gtps,
                "mean_a": 0.0,
                "finish": "active" if run > 0 else "done",
            })
            continue
        sm = VLLM_SPEC_RE.search(ln)
        if sm and rows:
            rows[-1]["mean_a"] = float(sm.group("mean_a"))
    return rows[-12:][::-1]


def _read_key() -> str:
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return os.environ.get("SPARK_API_KEY", "").strip()


def _parse_prometheus(text: str) -> tuple[dict[str, float], dict[str, str]]:
    metrics: dict[str, float] = {}
    runtime_info: dict[str, str] = {}
    vllm_req_total = 0.0
    vllm_req_err = 0.0
    vllm_req_abort = 0.0
    vllm_prompt_computed = 0.0
    vllm_prompt_cached_src = 0.0
    vllm_tool_calls = 0.0
    pos_re = re.compile(r'position="(\d+)"')
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("warpgrid_runtime_info{"):
            runtime_info["engine"] = "warpgrid"
            m = re.search(r"\{([^}]*)\}", line)
            if m:
                for k, v in re.findall(r'(\w+)="([^"]*)"', m.group(1)):
                    runtime_info[k] = v
            continue
        if line.startswith("vllm:cache_config_info{"):
            m = re.search(r"\{([^}]*)\}", line)
            if m:
                for k, v in re.findall(r'(\w+)="([^"]*)"', m.group(1)):
                    if k != "engine":
                        runtime_info[k] = v
            runtime_info["engine"] = "vllm"
            dtype = (runtime_info.get("cache_dtype") or "fp8").upper()
            runtime_info.setdefault("weight_format", "vLLM")
            runtime_info.setdefault("kv_format", f"{dtype} KV")
            continue
        if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{"):
            pm = pos_re.search(line)
            parts = line.split()
            if pm and len(parts) >= 2:
                try:
                    metrics[f"_mtp_pos_acc_{pm.group(1)}"] = float(parts[1])
                except ValueError:
                    pass
            continue
        if line.startswith("vllm:spec_decode_num_draft_tokens_per_pos_total{"):
            pm = pos_re.search(line)
            parts = line.split()
            if pm and len(parts) >= 2:
                try:
                    metrics[f"_mtp_pos_draft_{pm.group(1)}"] = float(parts[1])
                except ValueError:
                    pass
            continue
        if line.startswith("vllm:prompt_tokens_by_source_total{"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    val = float(parts[1])
                    if 'source="local_compute"' in line:
                        vllm_prompt_computed += val
                    elif 'source="local_cache_hit"' in line:
                        vllm_prompt_cached_src += val
                except ValueError:
                    pass
            continue
        if line.startswith("vllm:tool_call_parser_invocations_total{"):
            if 'outcome="tool_call"' in line:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        vllm_tool_calls += float(parts[1])
                    except ValueError:
                        pass
            continue
        if line.startswith("vllm:request_success_total{"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    val = float(parts[1])
                    vllm_req_total += val
                    if 'finished_reason="error"' in line:
                        vllm_req_err += val
                    elif 'finished_reason="abort"' in line:
                        vllm_req_abort += val
                except ValueError:
                    pass
            continue
        parts = line.split()
        if len(parts) >= 2:
            key = parts[0].split("{", 1)[0]
            try:
                metrics[key] = float(parts[1])
            except ValueError:
                pass
    if "vllm:generation_tokens_total" in metrics or any(k.startswith("vllm:") for k in metrics):
        runtime_info.setdefault("engine", "vllm")
        runtime_info.setdefault("weight_format", "vLLM")
        runtime_info.setdefault("kv_format", "KV Cache")
        metrics["_vllm_requests_done"] = vllm_req_total
        metrics["_vllm_errors"] = vllm_req_err
        metrics["_vllm_aborted"] = vllm_req_abort
        metrics["_vllm_prompt_computed"] = vllm_prompt_computed
        metrics["_vllm_prompt_cached_src"] = vllm_prompt_cached_src
        metrics["_vllm_tool_calls"] = vllm_tool_calls
    elif any(k.startswith("llamacpp:") for k in metrics):
        runtime_info.setdefault("engine", "llamacpp")
        runtime_info.setdefault("weight_format", "llama.cpp")
        runtime_info.setdefault("kv_format", "KV Cache")
    elif any(k.startswith("sglang:") for k in metrics):
        runtime_info.setdefault("engine", "sglang")
        runtime_info.setdefault("weight_format", "SGLang")
        runtime_info.setdefault("kv_format", "Radix KV")
    elif any(k.startswith("warpgrid_") for k in metrics):
        runtime_info.setdefault("engine", "warpgrid")
    return metrics, runtime_info


class TelemetryCollector:
    def __init__(self, explicit_url: str | None = None):
        self.explicit_url = explicit_url
        self.active_url: str | None = explicit_url
        self.hostname = socket.gethostname().split(".")[0]
        self._prev_ib: dict[str, tuple[int, int, float]] = {}
        self._prev_kv_sample: tuple[float, float, float] | None = None  # (ts, kv_in_use, gen_total)
        self._cached_model: str = ""
        self._last_slow_ts: float = 0.0
        self._cached_services: dict[str, str] = {}
        self._cached_recent: list[dict] = []
        self._cached_disk: dict = {}
        self._cached_gateway: dict = {}

    def _candidate_urls(self) -> list[str]:
        if self.explicit_url:
            return [self.explicit_url.rstrip("/")]
        urls = []
        if self.active_url:
            urls.append(self.active_url.rstrip("/"))
        for u in DEFAULT_URLS:
            if u and u.rstrip("/") not in urls:
                urls.append(u.rstrip("/"))
        return urls

    def _fetch_warpgrid(self) -> dict:
        key = _read_key()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        for base in self._candidate_urls():
            metrics: dict[str, float] = {}
            info: dict[str, str] = {}
            got_metrics = False
            try:
                req = urllib.request.Request(f"{base}/metrics", headers=headers)
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    raw = r.read().decode("utf-8", errors="replace")
                metrics, info = _parse_prometheus(raw)
                got_metrics = bool(metrics or info)
            except Exception:
                pass

            got_models = False
            if not got_metrics or self._cached_model in ("", "Offline") or (time.monotonic() - self._last_slow_ts) > 15:
                try:
                    mreq = urllib.request.Request(f"{base}/v1/models", headers=headers)
                    with urllib.request.urlopen(mreq, timeout=1.5) as mr:
                        mdata = json.loads(mr.read().decode("utf-8"))
                        if mdata.get("data"):
                            self._cached_model = mdata["data"][0].get("id", self._cached_model)
                            got_models = True
                except Exception:
                    pass

            if got_metrics or got_models:
                self.active_url = base
                if not got_metrics:
                    info = {"engine": "openai", "weight_format": "OpenAI API", "kv_format": "—"}
                return {
                    "online": True,
                    "endpoint": base,
                    "model": self._cached_model or "Active Model",
                    "metrics": metrics,
                    "runtime": info,
                }
        return {"online": False, "endpoint": self.active_url or "none", "model": "Offline", "metrics": {}, "runtime": {}}

    def _fetch_gpu(self) -> dict:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw,clocks.gr,pstate",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                def _f(s: str) -> float:
                    try:
                        return float(s)
                    except Exception:
                        return 0.0
                return {
                    "available": True,
                    "name": parts[0] if len(parts) > 0 else "NVIDIA GPU",
                    "util_pct": _f(parts[1]) if len(parts) > 1 else 0.0,
                    "temp_c": _f(parts[2]) if len(parts) > 2 else 0.0,
                    "power_w": _f(parts[3]) if len(parts) > 3 else 0.0,
                    "clock_mhz": _f(parts[4]) if len(parts) > 4 else 0.0,
                    "pstate": parts[5] if len(parts) > 5 else "?",
                }
        except Exception:
            pass
        # AMD ROCm fallback
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showuse", "--showtemp", "--showpower", "--json"],
                text=True, stderr=subprocess.DEVNULL, timeout=2.0,
            )
            data = json.loads(out)
            card = next(iter(data.values()), {}) if isinstance(data, dict) else {}
            if card:
                def _num(d: dict, prefix: str) -> float:
                    for k, v in d.items():
                        if prefix in k.lower():
                            m = re.search(r"([0-9.]+)", str(v))
                            if m:
                                return float(m.group(1))
                    return 0.0
                return {
                    "available": True,
                    "name": "AMD ROCm GPU",
                    "util_pct": _num(card, "gpu use"),
                    "temp_c": _num(card, "temp"),
                    "power_w": _num(card, "power"),
                    "clock_mhz": 0.0,
                    "pstate": "ROCm",
                }
        except Exception:
            pass
        return {"available": False}

    def _fetch_mem(self) -> dict:
        gib = 1024 ** 3
        if Path("/proc/meminfo").is_file():
            info: dict[str, int] = {}
            try:
                for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                    k, rest = ln.split(":", 1)
                    info[k] = int(rest.strip().split()[0]) * 1024
                tot = info.get("MemTotal", 0)
                avail = info.get("MemAvailable", 0)
                used = max(0, tot - avail)
                st = info.get("SwapTotal", 0)
                sf = info.get("SwapFree", 0)
                su = max(0, st - sf)
                return {
                    "total_gib": round(tot / gib, 2),
                    "used_gib": round(used / gib, 2),
                    "avail_gib": round(avail / gib, 2),
                    "used_pct": round((used / tot * 100.0) if tot else 0.0, 1),
                    "swap_total_gib": round(st / gib, 2),
                    "swap_used_gib": round(su / gib, 2),
                    "swap_pct": round((su / st * 100.0) if st else 0.0, 1),
                }
            except Exception:
                return {}
        if platform.system() == "Darwin":
            try:
                tot = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=1.5).strip())
                vm = subprocess.check_output(["vm_stat"], text=True, timeout=1.5)
                ps_m = re.search(r"page size of (\d+) bytes", vm)
                ps = int(ps_m.group(1)) if ps_m else 16384
                def _pages(lbl: str) -> int:
                    m = re.search(rf"{re.escape(lbl)}:\s+(\d+)", vm)
                    return int(m.group(1)) * ps if m else 0
                avail = _pages("Pages free") + _pages("Pages inactive") + _pages("Pages speculative")
                used = max(0, tot - avail)
                return {
                    "total_gib": round(tot / gib, 2),
                    "used_gib": round(used / gib, 2),
                    "avail_gib": round(avail / gib, 2),
                    "used_pct": round((used / tot * 100.0) if tot else 0.0, 1),
                    "swap_total_gib": 0.0,
                    "swap_used_gib": 0.0,
                    "swap_pct": 0.0,
                }
            except Exception:
                return {}
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                tot, avail = ms.ullTotalPhys, ms.ullAvailPhys
                used = max(0, tot - avail)
                return {
                    "total_gib": round(tot / gib, 2),
                    "used_gib": round(used / gib, 2),
                    "avail_gib": round(avail / gib, 2),
                    "used_pct": round((used / tot * 100.0) if tot else 0.0, 1),
                    "swap_total_gib": 0.0,
                    "swap_used_gib": 0.0,
                    "swap_pct": 0.0,
                }
        except Exception:
            pass
        return {}

    def _fetch_cluster_mem(self, local_mem: dict) -> dict:
        key = _read_key()
        hdrs = {"Authorization": f"Bearer {key}"} if key else {}
        for base in ("http://127.0.0.1:4000",):
            try:
                req = urllib.request.Request(f"{base}/spark/cluster-mem", headers=hdrs)
                with urllib.request.urlopen(req, timeout=1.2) as r:
                    return json.loads(r.read().decode("utf-8"))
            except Exception:
                pass
        node2_host = os.environ.get("SPARK_NODE2_HOST", "").strip()
        is_node2 = bool(node2_host and self.hostname == node2_host)
        return {
            "node_count": 1,
            "s1": None if is_node2 else local_mem,
            "s2": local_mem if is_node2 else None,
            "s2_gpu": {},
            "combined": local_mem,
        }

    def _fetch_rdma(self) -> list[dict]:
        now = time.monotonic()
        rails = []
        for dev in ("rocep1s0f0", "roceP2p1s0f0"):
            base = Path(f"/sys/class/infiniband/{dev}/ports/1")
            if not base.is_dir():
                continue
            try:
                state = (base / "state").read_text().strip()
                rate = (base / "rate").read_text().strip()
                cnt = base / "counters"
                rx_w = int((cnt / "port_rcv_data").read_text().strip())
                tx_w = int((cnt / "port_xmit_data").read_text().strip())
                rx_err = int((cnt / "port_rcv_errors").read_text().strip())
                tx_disc = int((cnt / "port_xmit_discards").read_text().strip())
            except Exception:
                continue
            rx_mbs = 0.0
            tx_mbs = 0.0
            if dev in self._prev_ib:
                prx, ptx, pts = self._prev_ib[dev]
                dt = max(0.05, now - pts)
                if rx_w >= prx:
                    rx_mbs = (rx_w - prx) * 4.0 / dt / 1e6
                if tx_w >= ptx:
                    tx_mbs = (tx_w - ptx) * 4.0 / dt / 1e6
            self._prev_ib[dev] = (rx_w, tx_w, now)
            rails.append({
                "dev": dev,
                "active": "ACTIVE" in state,
                "state": state,
                "rate": rate,
                "rx_mbs": round(rx_mbs, 2),
                "tx_mbs": round(tx_mbs, 2),
                "errors": rx_err + tx_disc,
            })
        return rails

    def _fetch_slow(self):
        # Services
        user_units = ["deepseek-tp", "gpt-mdns", "spark-queue", "spark-gateway", "spark2-codex-tunnel"]
        sys_units = ["open-webui", "caddy"]
        svc: dict[str, str] = {}
        try:
            out = subprocess.run(
                ["systemctl", "--user", "is-active", *user_units],
                capture_output=True, text=True, timeout=2.0,
            ).stdout.splitlines()
            for u, st in zip(user_units, out):
                svc[u] = st.strip()
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["systemctl", "is-active", *sys_units],
                capture_output=True, text=True, timeout=2.0,
            ).stdout.splitlines()
            for u, st in zip(sys_units, out):
                svc[u] = st.strip()
        except Exception:
            pass
        self._cached_services = svc

        # Disk (cross-platform via shutil.disk_usage)
        try:
            p = Path.home() / "models"
            du = shutil.disk_usage(p if p.exists() else Path.home())
            tot, used, free = du.total, du.used, du.free
            tb = 1024 ** 4
            self._cached_disk = {
                "total_tb": round(tot / tb, 2),
                "used_tb": round(used / tb, 2),
                "free_tb": round(free / tb, 2),
                "used_pct": round((used / tot * 100.0) if tot else 0.0, 1),
            }
        except Exception:
            self._cached_disk = {}

        # Recent activity: prefer rich gateway traces (all engines, includes prompt & tool calls),
        # falling back to active container logs (vLLM, etc.) or WarpGrid journal logs.
        reqs: list[dict] = []
        active_ctr = _discover_inference_container()
        if active_ctr:
            svc[active_ctr] = "active"
            self._cached_services = svc

        try:
            key = _read_key()
            hdrs = {"Authorization": f"Bearer {key}"} if key else {}
            rreq = urllib.request.Request("http://127.0.0.1:4000/spark/recent", headers=hdrs)
            with urllib.request.urlopen(rreq, timeout=1.5) as rr:
                gw_reqs = json.loads(rr.read().decode("utf-8")).get("recent") or []
                if gw_reqs and any(r.get("req_id") for r in gw_reqs):
                    reqs = gw_reqs
        except Exception:
            pass

        if not reqs and active_ctr:
            reqs = _fetch_vllm_recent_logs(active_ctr)
        if not reqs:
            for unit in ("deepseek-tp", "warpgrid-model"):
                try:
                    jout = subprocess.check_output(
                        ["journalctl", "--user", "-u", unit, "-n", "60", "--no-pager"],
                        text=True, stderr=subprocess.DEVNULL, timeout=2.0,
                    )
                    for ln in jout.splitlines():
                        m = REQ_RE.search(ln)
                        if m:
                            reqs.append({
                                "time": m.group("ts").split()[-1],
                                "slot": int(m.group("slot")),
                                "prompt": int(m.group("prompt")),
                                "cached": int(m.group("cached")),
                                "gen": int(m.group("gen")),
                                "ttft_ms": float(m.group("ttft")),
                                "tps": float(m.group("tps")),
                                "mean_a": float(m.group("mean_a")),
                                "finish": m.group("finish"),
                            })
                except Exception:
                    pass
            if reqs:
                reqs = reqs[-12:][::-1]
        if not reqs:
            try:
                key = _read_key()
                hdrs = {"Authorization": f"Bearer {key}"} if key else {}
                rreq = urllib.request.Request("http://127.0.0.1:4000/spark/recent", headers=hdrs)
                with urllib.request.urlopen(rreq, timeout=1.5) as rr:
                    reqs = json.loads(rr.read().decode("utf-8")).get("recent") or []
            except Exception:
                pass
        self._cached_recent = reqs[:12]
        # Gateway status & model catalog (for built-in model switcher & idle badge)
        try:
            key = _read_key()
            hdrs = {"Authorization": f"Bearer {key}"} if key else {}
            greq = urllib.request.Request("http://127.0.0.1:4000/spark/status", headers=hdrs)
            with urllib.request.urlopen(greq, timeout=1.2) as gr:
                self._cached_gateway = json.loads(gr.read().decode("utf-8"))
        except Exception:
            pass
        self._last_slow_ts = time.monotonic()

    def sample(self) -> dict:
        now = time.monotonic()
        if (now - self._last_slow_ts) >= 5.0 or not self._cached_services:
            self._fetch_slow()

        wg = self._fetch_warpgrid()
        m = wg.get("metrics") or {}
        rt = wg.get("runtime") or {}
        engine = rt.get("engine") or (
            "vllm" if "vllm:generation_tokens_total" in m
            else "llamacpp" if any(k.startswith("llamacpp:") for k in m)
            else "sglang" if any(k.startswith("sglang:") for k in m)
            else "warpgrid" if any(k.startswith("warpgrid_") for k in m)
            else "openai"
        )

        # Compute instantaneous live tok/s across all supported engines
        live_tps = 0.0
        if wg["online"]:
            if engine == "vllm":
                gen_now = m.get("vllm:generation_tokens_total", 0.0)
                kv_now = m.get("vllm:kv_cache_usage_perc", 0.0)
                if self._prev_kv_sample is not None:
                    pts, _, pgen = self._prev_kv_sample
                    dt = max(0.05, now - pts)
                    dgen = gen_now - pgen
                    if dgen > 0 and (dgen / dt) <= 400.0:
                        live_tps = dgen / dt
                self._prev_kv_sample = (now, kv_now, gen_now)
            elif engine == "llamacpp":
                gen_now = m.get("llamacpp:tokens_predicted_total", 0.0)
                kv_now = m.get("llamacpp:kv_cache_tokens", 0.0)
                if self._prev_kv_sample is not None:
                    pts, _, pgen = self._prev_kv_sample
                    dt = max(0.05, now - pts)
                    dgen = gen_now - pgen
                    if dgen > 0 and (dgen / dt) <= 400.0:
                        live_tps = dgen / dt
                if live_tps == 0.0 and m.get("llamacpp:requests_processing", 0.0) > 0:
                    live_tps = m.get("llamacpp:predicted_tokens_seconds", 0.0)
                self._prev_kv_sample = (now, kv_now, gen_now)
            elif engine == "sglang":
                live_tps = m.get("sglang:gen_throughput", 0.0)
                gen_now = m.get("sglang:generation_tokens_total", 0.0)
                if live_tps == 0.0 and self._prev_kv_sample is not None:
                    pts, _, pgen = self._prev_kv_sample
                    dt = max(0.05, now - pts)
                    dgen = gen_now - pgen
                    if dgen > 0 and (dgen / dt) <= 400.0:
                        live_tps = dgen / dt
                self._prev_kv_sample = (now, m.get("sglang:token_usage", 0.0), gen_now)
            elif engine == "warpgrid":
                kv_now = m.get("warpgrid_kv_tokens_in_use", 0.0)
                gen_now = m.get("warpgrid_generated_tokens_total", 0.0)
                active = m.get("warpgrid_requests_active", 0.0)
                if self._prev_kv_sample is not None:
                    pts, pkv, pgen = self._prev_kv_sample
                    dt = max(0.05, now - pts)
                    dgen = gen_now - pgen
                    dkv = kv_now - pkv
                    if active > 0 and dkv > 0 and (dkv / dt) <= 160.0:
                        live_tps = dkv / dt
                    elif dgen > 0 and (dgen / dt) <= 160.0:
                        live_tps = dgen / dt
                self._prev_kv_sample = (now, kv_now, gen_now)
            else:
                self._prev_kv_sample = None
        else:
            self._prev_kv_sample = None

        queue_status = ""
        try:
            if QUEUE_STATUS_FILE.is_file():
                queue_status = QUEUE_STATUS_FILE.read_text(encoding="utf-8").strip()
        except Exception:
            pass

        local_mem = self._fetch_mem()
        cluster_mem = self._fetch_cluster_mem(local_mem)

        if engine == "vllm":
            kv_cap = int(rt.get("kv_cache_size_tokens") or 1979838)
            kv_util = m.get("vllm:kv_cache_usage_perc", 0.0)
            kv_used = int(round(kv_cap * kv_util))
            gen_total = int(m.get("vllm:generation_tokens_total", 0))
            prompt_total = int(m.get("vllm:prompt_tokens_total", 0))
            prefix_q = m.get("vllm:prefix_cache_queries_total", 0.0)
            prefix_h = m.get("vllm:prefix_cache_hits_total", 0.0)
            prefix_pct = (prefix_h / prefix_q * 100.0) if prefix_q > 0 else 0.0

            dec_time = m.get("vllm:request_decode_time_seconds_sum", 0.0)
            dec_toks = m.get("vllm:request_generation_tokens_sum", 0.0)
            itl_sum = m.get("vllm:inter_token_latency_seconds_sum", 0.0)
            if dec_time > 0.01 and dec_toks > 0:
                decode_avg = dec_toks / dec_time
            elif itl_sum > 0.01 and gen_total > 0:
                decode_avg = gen_total / itl_sum
            else:
                decode_avg = live_tps

            ttft_cnt = m.get("vllm:time_to_first_token_seconds_count", 0.0)
            ttft_sum = m.get("vllm:time_to_first_token_seconds_sum", 0.0)
            ttft_avg_ms = (ttft_sum / ttft_cnt * 1000.0) if ttft_cnt > 0 else 0.0

            drafts = m.get("vllm:spec_decode_num_drafts_total", 0.0)
            draft_toks = m.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
            acc_toks = m.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
            spec_mean_a = (1.0 + acc_toks / drafts) if drafts > 0 else 0.0
            spec_acc_pct = (acc_toks / draft_toks * 100.0) if draft_toks > 0 else 0.0
            spec_pos_rates: list[float] = []
            for pos_i in range(5):
                da = m.get(f"_mtp_pos_acc_{pos_i}", 0.0)
                dd = m.get(f"_mtp_pos_draft_{pos_i}", 0.0)
                if dd > 0:
                    spec_pos_rates.append(round(min(100.0, max(0.0, da / dd * 100.0)), 1))

            prefill_toks = m.get("vllm:request_prefill_kv_computed_tokens_sum", 0.0)
            prefill_s = m.get("vllm:request_prefill_time_seconds_sum", 0.0)
            prefill_tps = (prefill_toks / prefill_s) if prefill_s > 0.05 else 0.0
            itl_ms = (1000.0 / decode_avg) if decode_avg > 0.1 else 0.0
            q_cnt = m.get("vllm:request_queue_time_seconds_count", 0.0)
            q_sum = m.get("vllm:request_queue_time_seconds_sum", 0.0)
            queue_wait_ms = (q_sum / q_cnt * 1000.0) if q_cnt > 0 else 0.0
            preemptions = int(m.get("vllm:num_preemptions_total", 0))

            created_ts = m.get("vllm:generation_tokens_created", 0.0)
            uptime_s = max(0.0, time.time() - created_ts) if created_ts > 1e9 else 0.0
            active_slots = int(m.get("vllm:num_requests_running", 0))
            pending = int(m.get("vllm:num_requests_waiting", 0))
            req_total = int(m.get("_vllm_requests_done", 0)) + active_slots

            engine_block = {
                "online": wg["online"],
                "endpoint": wg["endpoint"],
                "model": wg["model"],
                "engine": "vllm",
                "runtime": rt,
                "uptime_s": uptime_s,
                "load_s": 0.0,
                "decode_tps": round(decode_avg, 2),
                "live_tps": round(live_tps, 2),
                "prefill_tps": round(prefill_tps, 1),
                "itl_ms": round(itl_ms, 1),
                "queue_wait_ms": round(queue_wait_ms, 2),
                "preemptions": preemptions,
                "ttft_avg_ms": round(ttft_avg_ms, 1),
                "ttft_p50_ms": round(ttft_avg_ms, 1),
                "ttft_p95_ms": 0.0,
                "spec_mean_a": round(spec_mean_a, 2),
                "spec_accept_pct": round(spec_acc_pct, 1),
                "spec_pos_rates": spec_pos_rates,
                "prefix_hit_pct": round(prefix_pct, 1),
                "prefix_hit_tokens": int(prefix_h),
                "prompt_tokens_total": prompt_total,
                "gen_tokens_total": gen_total,
                "active_slots": active_slots,
                "max_slots": 4,
                "requests_active": active_slots,
                "pending": pending,
                "requests_total": req_total,
                "errors_total": int(m.get("_vllm_errors", 0)),
                "cancelled_total": int(m.get("_vllm_aborted", 0)),
                "kv_tokens": kv_used,
                "kv_cap": kv_cap,
                "kv_pct": round(kv_util * 100.0, 1),
                "kv_compression": 0.0,
            }
        elif engine == "llamacpp":
            gen_total = int(m.get("llamacpp:tokens_predicted_total", 0))
            gen_sec = m.get("llamacpp:tokens_predicted_seconds_total", 0.0)
            prompt_total = int(m.get("llamacpp:prompt_tokens_total", 0))
            prompt_sec = m.get("llamacpp:prompt_tokens_seconds_total", 0.0)
            decode_avg = (gen_total / gen_sec) if gen_sec > 0.01 else m.get("llamacpp:predicted_tokens_seconds", live_tps)
            prefill_tps = (prompt_total / prompt_sec) if prompt_sec > 0.01 else m.get("llamacpp:prompt_tokens_seconds", 0.0)
            kv_used = int(m.get("llamacpp:kv_cache_tokens", 0))
            kv_util = m.get("llamacpp:kv_cache_usage_ratio", 0.0)
            kv_cap = int(round(kv_used / kv_util)) if kv_util > 0.0005 else max(kv_used, 32768)
            active_slots = int(m.get("llamacpp:requests_processing", 0))
            pending = int(m.get("llamacpp:requests_deferred", 0))
            engine_block = {
                "online": wg["online"],
                "endpoint": wg["endpoint"],
                "model": wg["model"],
                "engine": "llamacpp",
                "runtime": rt,
                "uptime_s": 0.0,
                "load_s": 0.0,
                "decode_tps": round(decode_avg, 2),
                "live_tps": round(live_tps, 2),
                "prefill_tps": round(prefill_tps, 1),
                "itl_ms": round(1000.0 / decode_avg, 1) if decode_avg > 0.1 else 0.0,
                "queue_wait_ms": 0.0,
                "preemptions": 0,
                "ttft_avg_ms": 0.0,
                "ttft_p50_ms": 0.0,
                "ttft_p95_ms": 0.0,
                "spec_mean_a": 0.0,
                "spec_accept_pct": 0.0,
                "spec_pos_rates": [],
                "prefix_hit_pct": 0.0,
                "prefix_hit_tokens": 0,
                "prompt_tokens_total": prompt_total,
                "gen_tokens_total": gen_total,
                "active_slots": active_slots,
                "max_slots": max(4, active_slots),
                "requests_active": active_slots,
                "pending": pending,
                "requests_total": active_slots,
                "errors_total": 0,
                "cancelled_total": 0,
                "kv_tokens": kv_used,
                "kv_cap": kv_cap,
                "kv_pct": round(kv_util * 100.0, 1),
                "kv_compression": 0.0,
            }
        elif engine == "sglang":
            gen_total = int(m.get("sglang:generation_tokens_total", 0))
            prompt_total = int(m.get("sglang:prompt_tokens_total", 0))
            cached_tok = int(m.get("sglang:cached_tokens_total", 0))
            itl_cnt = m.get("sglang:inter_token_latency_seconds_count", 0.0)
            itl_sum = m.get("sglang:inter_token_latency_seconds_sum", 0.0)
            itl_ms = (itl_sum / itl_cnt * 1000.0) if itl_cnt > 0 else 0.0
            decode_avg = (1000.0 / itl_ms) if itl_ms > 0.1 else m.get("sglang:gen_throughput", live_tps)
            ttft_cnt = m.get("sglang:time_to_first_token_seconds_count", 0.0)
            ttft_sum = m.get("sglang:time_to_first_token_seconds_sum", 0.0)
            ttft_avg_ms = (ttft_sum / ttft_cnt * 1000.0) if ttft_cnt > 0 else 0.0
            kv_util = m.get("sglang:token_usage", 0.0)
            hit_rate = m.get("sglang:cache_hit_rate", 0.0) * 100.0
            active_slots = int(m.get("sglang:num_running_reqs", 0))
            pending = int(m.get("sglang:num_queue_reqs", 0))
            engine_block = {
                "online": wg["online"],
                "endpoint": wg["endpoint"],
                "model": wg["model"],
                "engine": "sglang",
                "runtime": rt,
                "uptime_s": 0.0,
                "load_s": 0.0,
                "decode_tps": round(decode_avg, 2),
                "live_tps": round(live_tps, 2),
                "prefill_tps": 0.0,
                "itl_ms": round(itl_ms, 1),
                "queue_wait_ms": 0.0,
                "preemptions": 0,
                "ttft_avg_ms": round(ttft_avg_ms, 1),
                "ttft_p50_ms": round(ttft_avg_ms, 1),
                "ttft_p95_ms": 0.0,
                "spec_mean_a": round(m.get("sglang:spec_accept_length", 0.0), 2),
                "spec_accept_pct": round(m.get("sglang:spec_accept_rate", 0.0) * 100.0, 1),
                "spec_pos_rates": [],
                "prefix_hit_pct": round(hit_rate, 1),
                "prefix_hit_tokens": cached_tok,
                "prompt_tokens_total": prompt_total,
                "gen_tokens_total": gen_total,
                "active_slots": active_slots,
                "max_slots": max(4, active_slots),
                "requests_active": active_slots,
                "pending": pending,
                "requests_total": active_slots,
                "errors_total": 0,
                "cancelled_total": 0,
                "kv_tokens": int(round(kv_util * 131072)),
                "kv_cap": 131072,
                "kv_pct": round(kv_util * 100.0, 1),
                "kv_compression": 0.0,
            }
        else:
            kv_used = int(m.get("warpgrid_kv_tokens_in_use", 0))
            kv_util = m.get("warpgrid_kv_cache_utilization_ratio", 0.0)
            kv_cap = int(round(kv_used / kv_util)) if kv_util > 0.0005 else 262144
            dec_wg = round(m.get("warpgrid_decode_tok_per_sec", 0.0), 2)
            engine_block = {
                "online": wg["online"],
                "endpoint": wg["endpoint"],
                "model": wg["model"],
                "engine": engine,
                "runtime": rt,
                "uptime_s": m.get("warpgrid_uptime_seconds", 0.0),
                "load_s": m.get("warpgrid_model_load_seconds", 0.0),
                "decode_tps": dec_wg,
                "live_tps": round(live_tps, 2),
                "prefill_tps": 0.0,
                "itl_ms": round(1000.0 / dec_wg, 1) if dec_wg > 0.1 else 0.0,
                "queue_wait_ms": 0.0,
                "preemptions": 0,
                "ttft_avg_ms": round(m.get("warpgrid_ttft_ms_avg", 0.0), 1),
                "ttft_p50_ms": round(m.get("warpgrid_ttft_ms_p50", 0.0), 1),
                "ttft_p95_ms": round(m.get("warpgrid_ttft_ms_p95", 0.0), 1),
                "spec_mean_a": round(m.get("warpgrid_spec_mean_tokens_per_step", 0.0), 2),
                "spec_accept_pct": round(m.get("warpgrid_spec_accept_ratio", 0.0) * 100.0, 1),
                "spec_pos_rates": [],
                "prefix_hit_pct": round(m.get("warpgrid_prefix_cache_hit_ratio", 0.0) * 100.0, 1),
                "prefix_hit_tokens": int(m.get("warpgrid_prefix_cache_hit_tokens_total", 0)),
                "prompt_tokens_total": int(m.get("warpgrid_prompt_tokens_total", 0)),
                "gen_tokens_total": int(m.get("warpgrid_generated_tokens_total", 0)),
                "active_slots": int(m.get("warpgrid_active_slots", 0)),
                "max_slots": int(m.get("warpgrid_max_slots", 4)),
                "requests_active": int(m.get("warpgrid_requests_active", 0)),
                "pending": int(m.get("warpgrid_pending_requests", 0)),
                "requests_total": int(m.get("warpgrid_requests_total", 0)),
                "errors_total": int(m.get("warpgrid_requests_errors_total", 0)),
                "cancelled_total": int(m.get("warpgrid_requests_cancelled_total", 0)),
                "kv_tokens": kv_used,
                "kv_cap": kv_cap,
                "kv_pct": round(kv_util * 100.0, 1),
                "kv_compression": round(m.get("warpgrid_kv_compression_ratio", 0.0), 1),
            }

        local_gpu = self._fetch_gpu()
        s2_gpu = cluster_mem.get("s2_gpu") or {}
        node2_host = os.environ.get("SPARK_NODE2_HOST", "").strip()
        if node2_host and self.hostname == node2_host and local_gpu.get("available"):
            s1_gpu = {}
            s2_gpu = local_gpu
        else:
            s1_gpu = local_gpu if local_gpu.get("available") else {}

        p1 = float(s1_gpu.get("power_w", 0.0))
        p2 = float(s2_gpu.get("power_w", 0.0))
        total_w = round(p1 + p2, 1)
        eff_tps = engine_block["live_tps"] if engine_block["live_tps"] > 0.5 else engine_block["decode_tps"]
        tok_per_w = round(eff_tps / total_w, 2) if total_w > 1.0 else 0.0

        def _is_throttled(g: dict) -> bool:
            clk = float(g.get("clock_mhz", 0.0))
            return float(g.get("util_pct", 0.0)) >= 30.0 and 0.0 < clk < 1800.0

        cluster_gpu = {
            "s1": s1_gpu,
            "s2": s2_gpu,
            "total_power_w": total_w,
            "tok_per_watt": tok_per_w,
            "s1_throttled": _is_throttled(s1_gpu),
            "s2_throttled": _is_throttled(s2_gpu),
        }

        # Fast 1s refresh of gateway /spark/recent during active generation so LIVE NOW banner stays smooth
        if engine_block["active_slots"] > 0 or any(r.get("finish") == "streaming" for r in self._cached_recent):
            try:
                key = _read_key()
                hdrs = {"Authorization": f"Bearer {key}"} if key else {}
                rreq = urllib.request.Request("http://127.0.0.1:4000/spark/recent", headers=hdrs)
                with urllib.request.urlopen(rreq, timeout=0.8) as rr:
                    gw_live = json.loads(rr.read().decode("utf-8")).get("recent") or []
                    if gw_live and any(r.get("req_id") for r in gw_live):
                        self._cached_recent = gw_live[:12]
            except Exception:
                pass

        # Cross-engine Prompt Analytics summary (privacy-safe: counts/latencies only, never text)
        p_tot = int(engine_block["prompt_tokens_total"])
        g_tot = int(engine_block["gen_tokens_total"])
        p_hit = int(engine_block["prefix_hit_tokens"])
        if engine == "vllm":
            p_cnt = m.get("vllm:request_prompt_tokens_count", 0.0)
            p_sum = m.get("vllm:request_prompt_tokens_sum", 0.0)
            g_cnt = m.get("vllm:request_generation_tokens_count", 0.0)
            g_sum = m.get("vllm:request_generation_tokens_sum", 0.0)
            pf_cnt = m.get("vllm:request_prefill_time_seconds_count", 0.0)
            pf_sum = m.get("vllm:request_prefill_time_seconds_sum", 0.0)
            dc_cnt = m.get("vllm:request_decode_time_seconds_count", 0.0)
            dc_sum = m.get("vllm:request_decode_time_seconds_sum", 0.0)
            e2e_cnt = m.get("vllm:e2e_request_latency_seconds_count", 0.0)
            e2e_sum = m.get("vllm:e2e_request_latency_seconds_sum", 0.0)
            avg_prompt_tok = int(round(p_sum / p_cnt)) if p_cnt > 0 else (p_tot // max(1, engine_block["requests_total"]))
            avg_gen_tok = int(round(g_sum / g_cnt)) if g_cnt > 0 else (g_tot // max(1, engine_block["requests_total"]))
            p_comp = int(m.get("_vllm_prompt_computed", 0)) or max(0, p_tot - p_hit)
            p_cached = int(m.get("_vllm_prompt_cached_src", 0)) or p_hit
            avg_prefill_s = round(pf_sum / pf_cnt, 2) if pf_cnt > 0 else 0.0
            avg_decode_s = round(dc_sum / dc_cnt, 2) if dc_cnt > 0 else 0.0
            avg_e2e_s = round(e2e_sum / e2e_cnt, 2) if e2e_cnt > 0 else 0.0
            tool_calls = int(m.get("_vllm_tool_calls", 0))
        else:
            r_cnt = max(1, int(engine_block["requests_total"]))
            avg_prompt_tok = p_tot // r_cnt if p_tot > 0 else 0
            avg_gen_tok = g_tot // r_cnt if g_tot > 0 else 0
            p_comp = max(0, p_tot - p_hit)
            p_cached = p_hit
            avg_prefill_s = round(engine_block["ttft_avg_ms"] / 1000.0, 2)
            avg_decode_s = 0.0
            avg_e2e_s = 0.0
            tool_calls = sum(1 for r in self._cached_recent if r.get("finish") == "tool_calls")

        pf_tps = float(engine_block.get("prefill_tps", 0.0))
        prefill_saved_s = round(p_cached / pf_tps, 1) if (p_cached > 0 and pf_tps > 1.0) else 0.0
        if p_tot > 0 and g_tot > 0:
            io_ratio = f"1:{g_tot / p_tot:.1f}" if g_tot >= p_tot else f"{p_tot / g_tot:.1f}:1"
        else:
            io_ratio = "—"

        prompt_stats = {
            "avg_prompt_tok": avg_prompt_tok,
            "avg_gen_tok": avg_gen_tok,
            "prompt_computed_tok": p_comp,
            "prompt_cached_tok": p_cached,
            "prefill_tps": round(pf_tps, 1),
            "avg_prefill_s": avg_prefill_s,
            "avg_decode_s": avg_decode_s,
            "avg_e2e_s": avg_e2e_s,
            "prefill_saved_s": prefill_saved_s,
            "io_ratio": io_ratio,
            "tool_calls": tool_calls,
        }

        return {
            "timestamp": datetime.now().astimezone().strftime("%H:%M:%S"),
            "host": self.hostname,
            "warpgrid": engine_block,
            "prompt_stats": prompt_stats,
            "gpu": local_gpu,
            "cluster_gpu": cluster_gpu,
            "memory": local_mem,
            "cluster_memory": cluster_mem,
            "rdma": self._fetch_rdma(),
            "disk": self._cached_disk,
            "services": dict(self._cached_services),
            "gateway": dict(self._cached_gateway),
            "queue_status": queue_status,
            "recent": list(self._cached_recent),
        }


def fmt_uptime(sec: float) -> str:
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, sec2 = divmod(rem, 60)
    if h >= 24:
        d, h = divmod(h, 24)
        return f"{d}d {h:02d}h {m:02d}m"
    return f"{h:02d}h {m:02d}m {sec2:02d}s"


def fmt_k(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(n)


# ============================================================================
# CLI MODE (Rich live dashboard or one-shot / plain fallback)
# ============================================================================
def build_rich_view(snap: dict):
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    wg = snap["warpgrid"]
    gpu = snap["gpu"]
    mem = snap["memory"]
    rdma = snap["rdma"]

    status_badge = "[bold bright_green]● ONLINE[/]" if wg["online"] else "[bold red]● OFFLINE[/]"
    rt = wg.get("runtime") or {}
    rt_str = f"{rt.get('weight_format', '')} · {rt.get('kv_format', '')} · {rt.get('gpu_name', '')}".strip(" ·")

    header = Text.from_markup(
        f"[bold bright_green]⚡ DGX SPARK CLUSTER TELEMETRY[/]   "
        f"[cyan]{snap['host']}[/]   {status_badge}   "
        f"[bold white]{wg['model']}[/] [dim]({rt_str})[/]   "
        f"[dim]Up {fmt_uptime(wg['uptime_s'])} · {snap['timestamp']}[/]"
    )

    # KPI table
    kpi = Table(expand=True, box=None, padding=(0, 1))
    kpi.add_column("Inference", style="bold")
    kpi.add_column("Speculation & Cache")
    kpi.add_column("GPU (Local)")
    kpi.add_column("Memory & Disk")

    tps_txt = f"[bold bright_green]{wg['decode_tps']:.2f} tok/s[/]"
    if wg["live_tps"] > 0.5:
        tps_txt += f"  [cyan](live {wg['live_tps']:.1f})[/]"
    pf_txt = f" · Prefill {wg['prefill_tps']:.0f} t/s" if wg.get("prefill_tps", 0) > 1 else ""
    col1 = (
        f"Decode:   {tps_txt} (ITL {wg.get('itl_ms', 0):.0f}ms{pf_txt})\n"
        f"TTFT:     P50 [cyan]{wg['ttft_p50_ms']:.0f}ms[/] · Avg {wg['ttft_avg_ms']:.0f}ms · Q-wait {wg.get('queue_wait_ms', 0):.1f}ms\n"
        f"Slots:    [magenta]{wg['active_slots']}/{wg['max_slots']}[/] active · {wg['pending']} queued · {wg['requests_total']} reqs ({wg.get('preemptions', 0)} pre)\n"
        f"KV Cache: {fmt_k(wg['kv_tokens'])}/{fmt_k(wg['kv_cap'])} ({wg['kv_pct']:.1f}%)"
    )
    pos_rates = wg.get("spec_pos_rates") or []
    pos_str = " ".join(f"P{i+1}:{v:.0f}%" for i, v in enumerate(pos_rates)) if pos_rates else ""
    spec_lbl = "MTP" if wg.get("engine") == "vllm" else "DSpark"
    col2 = (
        f"{spec_lbl}:   [bold cyan]{wg['spec_mean_a']:.2f} tok/step[/] ({wg['spec_accept_pct']:.1f}% accept)\n"
        + (f"Drafts:   [dim]{pos_str}[/]\n" if pos_str else "")
        + f"Prefix:   [bold green]{wg['prefix_hit_pct']:.1f}%[/] hit ({fmt_k(wg['prefix_hit_tokens'])}/{fmt_k(wg['prompt_tokens_total'])})\n"
        f"Output:   {fmt_k(wg['gen_tokens_total'])} generated tokens"
    )
    cg = snap.get("cluster_gpu") or {}
    s1g, s2g = cg.get("s1") or {}, cg.get("s2") or {}
    if gpu.get("available"):
        t_col = "green" if gpu["temp_c"] < 70 else ("yellow" if gpu["temp_c"] < 82 else "red")
        s2_clk = f" · {s2g['clock_mhz']:.0f}MHz" if s2g.get("clock_mhz") else ""
        s2_line = (
            f"Spark 2:  {s2g['util_pct']:.0f}% · {s2g['temp_c']:.0f}°C · {s2g['power_w']:.1f}W{s2_clk}\n"
            if "util_pct" in s2g else ""
        )
        col3 = (
            f"Spark 1:  [bold]{gpu['util_pct']:.0f}%[/] · [{t_col}]{gpu['temp_c']:.0f}°C[/] · {gpu['power_w']:.1f}W · {gpu['clock_mhz']:.0f}MHz\n"
            f"{s2_line}"
            f"Cluster:  [bold yellow]{cg.get('total_power_w', gpu['power_w']):.1f} W[/] · [cyan]{cg.get('tok_per_watt', 0):.2f} tok/W[/]"
        )
    else:
        col3 = "GPU telemetry unavailable"

    dk = snap.get("disk") or {}
    cm = snap.get("cluster_memory") or {}
    comb = cm.get("combined") or mem
    s1m, s2m = cm.get("s1"), cm.get("s2")
    if s1m and s2m:
        ram_line = (
            f"Cluster:  [bold]{comb.get('used_gib', 0):.1f}/{comb.get('total_gib', 0):.1f} GiB[/] "
            f"([green]{comb.get('avail_gib', 0):.1f}G free[/])\n"
            f"Nodes:    S1 {s1m['used_gib']:.1f}G ({s1m['avail_gib']:.1f}G free) · S2 {s2m['used_gib']:.1f}G ({s2m['avail_gib']:.1f}G free)\n"
        )
    else:
        ram_line = (
            f"RAM:      [bold]{mem.get('used_gib', 0):.1f}/{mem.get('total_gib', 0):.1f} GiB[/] "
            f"([green]{mem.get('avail_gib', 0):.1f}G free[/])\n"
        )
    col4 = (
        f"{ram_line}"
        f"Swap:     {comb.get('swap_used_gib', 0):.1f}/{comb.get('swap_total_gib', 0):.1f} GiB ({comb.get('swap_pct', 0):.0f}%)\n"
        f"NVMe:     {dk.get('free_tb', 0):.2f} TB free ({dk.get('used_pct', 0):.0f}% used)\n"
        f"Queue:    [dim]{snap['queue_status'] or 'idle/local'}[/]"
    )
    kpi.add_row(col1, col2, col3, col4)

    # RDMA + Services row
    net = Table(expand=True, show_header=True, header_style="bold cyan")
    net.add_column("RDMA Rail")
    net.add_column("State")
    net.add_column("Link Rate")
    net.add_column("RX MB/s", justify="right")
    net.add_column("TX MB/s", justify="right")
    net.add_column("Errors", justify="right")
    for r in rdma:
        st_s = "[green]ACTIVE[/]" if r["active"] else "[red]DOWN[/]"
        err_s = "[green]0[/]" if r["errors"] == 0 else f"[red]{r['errors']}[/]"
        net.add_row(r["dev"], st_s, r["rate"], f"{r['rx_mbs']:.1f}", f"{r['tx_mbs']:.1f}", err_s)

    svc_pills = []
    for name, st in snap["services"].items():
        if st == "active":
            svc_pills.append(f"[green]● {name}[/]")
        elif st in ("inactive", "failed"):
            svc_pills.append(f"[dim]○ {name}[/]")
    svc_line = Text.from_markup("  ".join(svc_pills) or "[dim]No tracked local units[/]")

    items = [
        Panel(header, border_style="bright_green"),
        Panel(kpi, title="[bold]Cluster Overview[/]", border_style="cyan"),
        Panel(Group(net, Text(""), svc_line), title="[bold]Dual-Rail RDMA & Services[/]", border_style="blue"),
    ]

    if snap["recent"]:
        rtab = Table(expand=True, show_header=True, header_style="bold magenta")
        rtab.add_column("Time")
        rtab.add_column("Slot", justify="right")
        rtab.add_column("Prompt (Cached)", justify="right")
        rtab.add_column("Gen", justify="right")
        rtab.add_column("TTFT", justify="right")
        rtab.add_column("tok/s", justify="right")
        rtab.add_column("mean_a", justify="right")
        rtab.add_column("Finish")
        for r in snap["recent"][:8]:
            tps_s = f"[bold bright_green]{r['tps']:.2f}[/]" if r["tps"] >= 25 else f"{r['tps']:.2f}"
            prompt_s = r.get("prompt_label") or f"{r['prompt']:,} ({r['cached']:,})"
            ttft_s = r.get("ttft_label") or (f"{r['ttft_ms']/1000:.2f}s" if r["ttft_ms"] >= 1000 else f"{r['ttft_ms']:.0f}ms")
            rtab.add_row(
                r["time"],
                str(r["slot"]),
                prompt_s,
                f"{r['gen']:,}",
                ttft_s,
                tps_s,
                f"{r['mean_a']:.2f}",
                r["finish"],
            )
        items.append(Panel(rtab, title="[bold]Recent Inference Requests[/]", border_style="magenta"))

    return Group(*items)


def run_cli(collector: TelemetryCollector, once: bool, interval: float):
    try:
        from rich.console import Console
        from rich.live import Live
    except ImportError:
        snap = collector.sample()
        print(json.dumps(snap, indent=2))
        return

    console = Console()
    if once:
        # Warm RDMA delta briefly
        collector.sample()
        time.sleep(0.5)
        snap = collector.sample()
        console.print(build_rich_view(snap))
        return

    with Live(build_rich_view(collector.sample()), console=console, refresh_per_second=2, screen=True) as live:
        try:
            while True:
                time.sleep(interval)
                live.update(build_rich_view(collector.sample()))
        except KeyboardInterrupt:
            pass


# ============================================================================
# GUI MODE (PyQt5 — Dark Obsidian Glass Theme + Smooth Anti-Aliased Graphs)
# ============================================================================
def run_gui(collector: TelemetryCollector, interval: float):
    try:
        from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal, QPoint, QPointF, QRect, QRectF
        from PyQt5.QtGui import (
            QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient,
        )
        from PyQt5.QtPrintSupport import QPrinter
        from PyQt5.QtWidgets import (
            QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
            QHBoxLayout, QHeaderView, QLabel, QMainWindow, QPlainTextEdit, QProgressBar,
            QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
        )
    except ImportError as e:
        sys.exit(f"PyQt5 is required for --gui ({e}). Use CLI mode without --gui.")

    def _clip_text(text: str, limit: int) -> str:
        s = str(text or "").strip()
        if len(s) <= limit:
            return s
        omitted = len(s) - limit
        return s[:limit].rstrip() + f"\n… [truncated {omitted:,} chars]"

    def _wrap_mono_lines(text: str, max_chars: int) -> list[str]:
        width = max(32, max_chars)
        out: list[str] = []
        for raw_line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if not raw_line:
                out.append("")
                continue
            lead_len = len(raw_line) - len(raw_line.lstrip(" "))
            indent = " " * min(lead_len, 12)
            body = raw_line[lead_len:] if lead_len else raw_line
            if len(raw_line) <= width:
                out.append(raw_line)
                continue
            first = True
            while body:
                avail = max(16, width - (lead_len if first else len(indent)))
                if len(body) <= avail:
                    out.append(((" " * lead_len) if first else indent) + body)
                    break
                cut = body.rfind(" ", 0, avail + 1)
                if cut < avail // 3:
                    cut = avail
                chunk = body[:cut].rstrip()
                if not chunk:
                    chunk = body[:avail]
                    cut = avail
                out.append(((" " * lead_len) if first else indent) + chunk)
                body = body[cut:].lstrip(" ")
                first = False
        return out or [""]

    def export_report_to_pdf(
        pixmap: QPixmap,
        pdf_path: str,
        footer_text: str,
        rows: list[dict] | None = None,
        header_meta: str = "",
    ) -> None:
        printer = QPrinter(QPrinter.HighResolution)
        printer.setOutputFormat(QPrinter.PdfFormat)
        printer.setOrientation(QPrinter.Landscape)
        printer.setPageSize(QPrinter.Letter)
        printer.setFullPage(True)
        printer.setOutputFileName(pdf_path)

        painter = QPainter()
        if not painter.begin(printer):
            raise RuntimeError(f"Failed to open PDF output: {pdf_path}")
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            page_rect = printer.pageRect()
            pw, ph = page_rect.width(), page_rect.height()
            dpi = max(72, int(printer.resolution() or 300))

            def pt(v: float) -> int:
                return max(1, int(round(v * dpi / 72.0)))

            margin_x = int(pw * 0.028)
            margin_top = int(ph * 0.028)
            footer_h = int(ph * 0.036)
            content_w = max(100, pw - 2 * margin_x)
            rows_list = list(rows or [])

            def draw_page_footer(page_num: int, extra_right: str = "") -> None:
                painter.setPen(QColor("#1e293b"))
                painter.drawLine(margin_x, ph - footer_h, pw - margin_x, ph - footer_h)
                painter.setPen(QColor("#64748b"))
                f_foot = QFont("Monospace")
                f_foot.setPointSize(7)
                painter.setFont(f_foot)
                foot_rect = QRect(margin_x, ph - footer_h + pt(3), content_w, footer_h - pt(4))
                painter.drawText(foot_rect, Qt.AlignLeft | Qt.AlignVCenter, footer_text)
                right_txt = f"Page {page_num}" + (f"  ·  {extra_right}" if extra_right else "")
                painter.drawText(foot_rect, Qt.AlignRight | Qt.AlignVCenter, right_txt)

            # ---- PAGE 1: Frozen Full-Layout Dashboard Snapshot ----
            painter.fillRect(0, 0, pw, ph, QColor("#0a0e14"))
            avail_h = max(100, ph - margin_top - footer_h - pt(8))
            scaled = pixmap.scaled(content_w, avail_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            dx = margin_x + (content_w - scaled.width()) // 2
            dy = margin_top + (avail_h - scaled.height()) // 2
            painter.drawPixmap(dx, dy, scaled)
            p1_note = f"{len(rows_list)} expanded inference row(s) attached" if rows_list else "Dashboard Overview"
            draw_page_footer(1, p1_note)

            if not rows_list:
                return

            # ---- PAGE 2+: Expanded Inference & Tool-Call Activity Report ----
            f_title = QFont("Sans Serif")
            f_title.setPointSize(11)
            f_title.setBold(True)
            f_sub = QFont("Monospace")
            f_sub.setPointSize(7)
            f_card_hdr = QFont("Sans Serif")
            f_card_hdr.setPointSize(9)
            f_card_hdr.setBold(True)
            f_badge = QFont("Monospace")
            f_badge.setPointSize(7)
            f_badge.setBold(True)
            f_sec_hdr = QFont("Sans Serif")
            f_sec_hdr.setPointSize(7)
            f_sec_hdr.setBold(True)
            f_mono = QFont("Monospace")
            f_mono.setPointSize(7)
            f_metrics = QFont("Monospace")
            f_metrics.setPointSize(7)

            painter.setFont(f_mono)
            fm_mono = painter.fontMetrics()
            mono_line_h = max(pt(9.5), fm_mono.lineSpacing())
            mono_char_w = max(1, fm_mono.horizontalAdvance("W"))

            painter.setFont(f_metrics)
            fm_met = painter.fontMetrics()
            met_line_h = max(pt(9.5), fm_met.lineSpacing())

            page_num = 1
            page_bottom = ph - footer_h - pt(8)

            def start_detail_page(continued: bool = False) -> int:
                nonlocal page_num
                printer.newPage()
                page_num += 1
                painter.fillRect(0, 0, pw, ph, QColor("#0a0e14"))

                top_y = margin_top
                # Accent bar
                painter.fillRect(margin_x, top_y + pt(1), pt(3.5), pt(14), QColor("#76b900"))
                painter.setFont(f_title)
                painter.setPen(QColor("#f8fafc"))
                hdr_txt = "EXPANDED INFERENCE & TOOL-CALL ACTIVITY" + (" (CONT.)" if continued else "")
                painter.drawText(QRect(margin_x + pt(9), top_y - pt(1), int(content_w * 0.62), pt(18)), Qt.AlignLeft | Qt.AlignVCenter, hdr_txt)

                painter.setFont(f_sub)
                painter.setPen(QColor("#94a3b8"))
                meta_txt = f"{len(rows_list)} request(s)" + (f"  ·  {header_meta}" if header_meta else "")
                painter.drawText(QRect(margin_x, top_y, content_w, pt(16)), Qt.AlignRight | Qt.AlignVCenter, meta_txt)

                line_y = top_y + pt(20)
                painter.setPen(QColor("#1e293b"))
                painter.drawLine(margin_x, line_y, pw - margin_x, line_y)
                draw_page_footer(page_num, "Expanded Inference Rows")
                return line_y + pt(8)

            y = start_detail_page(continued=False)

            def draw_section_box(
                label: str,
                body_text: str,
                accent_hex: str,
                body_color_hex: str = "#e2e8f0",
                bg_hex: str = "#0c131d",
                row_label_for_cont: str = "",
            ) -> None:
                nonlocal y
                box_pad_x = pt(8)
                box_pad_y = pt(5)
                sec_hdr_h = pt(12)
                inner_w = max(pt(120), content_w - 2 * box_pad_x - pt(4))
                max_chars = max(48, int((inner_w / mono_char_w) * 0.96))
                lines = _wrap_mono_lines(body_text, max_chars)

                idx = 0
                part = 0
                while idx < len(lines):
                    min_needed = box_pad_y * 2 + sec_hdr_h + mono_line_h + pt(4)
                    if y + min_needed > page_bottom:
                        y = start_detail_page(continued=True)
                    avail_for_lines = page_bottom - y - box_pad_y * 2 - sec_hdr_h - pt(2)
                    fit_lines = max(1, int(avail_for_lines // mono_line_h))
                    chunk = lines[idx : idx + fit_lines]
                    box_h = box_pad_y * 2 + sec_hdr_h + len(chunk) * mono_line_h

                    # Draw box background & border
                    box_rect = QRectF(margin_x, y, content_w, box_h)
                    painter.setPen(QPen(QColor("#1e293b"), pt(0.75)))
                    painter.setBrush(QColor(bg_hex))
                    painter.drawRoundedRect(box_rect, pt(4), pt(4))
                    # Colored left accent strip
                    painter.fillRect(QRectF(margin_x + pt(0.5), y + pt(2), pt(2.5), box_h - pt(4)), QColor(accent_hex))

                    # Section label
                    painter.setFont(f_sec_hdr)
                    painter.setPen(QColor(accent_hex))
                    lbl = label if part == 0 else f"{label} (continued{(' — ' + row_label_for_cont) if row_label_for_cont else ''})"
                    painter.drawText(
                        QRect(margin_x + box_pad_x, int(y + box_pad_y - pt(1)), inner_w, sec_hdr_h),
                        Qt.AlignLeft | Qt.AlignVCenter,
                        lbl,
                    )

                    # Wrapped monospace body lines
                    painter.setFont(f_mono)
                    painter.setPen(QColor(body_color_hex))
                    ly = int(y + box_pad_y + sec_hdr_h)
                    for line in chunk:
                        painter.drawText(QRect(margin_x + box_pad_x, ly, inner_w, mono_line_h + pt(1)), Qt.AlignLeft | Qt.AlignVCenter, line)
                        ly += mono_line_h

                    y = int(y + box_h + pt(5))
                    idx += len(chunk)
                    part += 1

            for row_idx, rec in enumerate(rows_list, 1):
                fin = str(rec.get("finish") or "stop")
                accent_hex, badge_bg = (
                    ("#38bdf8", "#0f2c3a") if fin == "streaming"
                    else ("#c084fc", "#2e1846") if "tool" in fin
                    else ("#76b900", "#14331a") if fin in ("stop", "done", "active")
                    else ("#fbbf24", "#3a250d")
                )
                rid = str(rec.get("req_id") or "")
                t_str = str(rec.get("time") or "—")
                model_str = str(rec.get("model") or "engine")
                ep_str = str(rec.get("endpoint") or "engine-log")
                row_tag = f"#{row_idx} · {t_str}" + (f" · {rid}" if rid else "")

                pr = int(rec.get("prompt") or 0)
                ca = int(rec.get("cached") or 0)
                hit = float(rec.get("hit_pct") or (ca / pr * 100.0 if pr > 0 else 0.0))
                gen = int(rec.get("gen") or 0)
                ttft_ms = float(rec.get("ttft_ms") or 0.0)
                ttft_s = f"{ttft_ms / 1000:.2f}s" if ttft_ms >= 1000 else f"{ttft_ms:.0f}ms"
                tps_v = float(rec.get("tps") or 0.0)
                pre_tps = float(rec.get("prefill_tps") or 0.0)
                tot_s = float(rec.get("total_s") or 0.0)
                mean_a = float(rec.get("mean_a") or 0.0)
                turns = int(rec.get("turns") or 0)
                roles = rec.get("roles") or {}
                role_s = " ".join(f"{k}:{v}" for k, v in roles.items()) if roles else f"slot {rec.get('slot', 0)}"
                params = rec.get("params") or {}
                param_s = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "defaults"
                tcalls = rec.get("tool_calls") or []
                avail_tools = rec.get("available_tools") or []
                r_chars = int(rec.get("reasoning_chars") or 0)
                o_chars = int(rec.get("output_chars") or 0)

                hdr_bar_h = pt(22)
                met_bar_h = pt(10) + met_line_h * 2
                # Prevent orphan card header near bottom of page
                if y + hdr_bar_h + met_bar_h + pt(46) > page_bottom:
                    y = start_detail_page(continued=True)

                # Card Header Banner
                hdr_rect = QRectF(margin_x, y, content_w, hdr_bar_h)
                painter.setPen(QPen(QColor("#243247"), pt(0.8)))
                painter.setBrush(QColor("#111926"))
                painter.drawRoundedRect(hdr_rect, pt(4), pt(4))
                painter.fillRect(QRectF(margin_x + pt(0.5), y + pt(1), pt(3.5), hdr_bar_h - pt(2)), QColor(accent_hex))

                painter.setFont(f_card_hdr)
                painter.setPen(QColor("#f8fafc"))
                left_hdr = f"#{row_idx}  ·  {t_str}  ·  {model_str}"
                if rid:
                    left_hdr += f"  ·  {ep_str}  ·  {rid}"
                else:
                    left_hdr += f"  ·  {rec.get('prompt_label') or 'engine-log'}"
                painter.drawText(QRect(margin_x + pt(10), y, int(content_w * 0.76), hdr_bar_h), Qt.AlignLeft | Qt.AlignVCenter, left_hdr)

                # State Pill on right of card header
                pill_w = pt(72)
                pill_h = pt(14)
                pill_x = margin_x + content_w - pill_w - pt(6)
                pill_y = y + (hdr_bar_h - pill_h) // 2
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(badge_bg))
                painter.drawRoundedRect(QRectF(pill_x, pill_y, pill_w, pill_h), pt(3), pt(3))
                painter.setFont(f_badge)
                painter.setPen(QColor(accent_hex))
                painter.drawText(QRect(pill_x, pill_y, pill_w, pill_h), Qt.AlignCenter, fin.upper())

                y += hdr_bar_h + pt(3)

                # Metrics Summary Strip (2 compact monospace lines)
                met_rect = QRectF(margin_x, y, content_w, met_bar_h)
                painter.setPen(QPen(QColor("#1a2433"), pt(0.7)))
                painter.setBrush(QColor("#0e1520"))
                painter.drawRoundedRect(met_rect, pt(3), pt(3))
                painter.setFont(f_metrics)
                painter.setPen(QColor("#cbd5e1"))
                m1 = (
                    f"Tokens: In {pr:,} ({ca:,} cached · {hit:.0f}%)  |  Out {gen:,} ({r_chars:,}r / {o_chars:,}c)  |  "
                    f"Decode: {tps_v:.2f} t/s  |  Prefill: {pre_tps:.0f} t/s  |  TTFT: {ttft_s}  |  E2E: {tot_s:.2f}s"
                )
                if mean_a > 0:
                    m1 += f"  |  mean_a: {mean_a:.2f}"
                m2 = (
                    f"Turns: {turns} ({role_s})  |  Tools Attached: {int(rec.get('tools') or len(avail_tools))}  |  "
                    f"Tools Invoked: {len(tcalls)}  |  Sampling: {param_s}"
                )
                painter.drawText(QRect(margin_x + pt(8), y + pt(4), content_w - pt(16), met_line_h), Qt.AlignLeft | Qt.AlignVCenter, m1)
                painter.setPen(QColor("#94a3b8"))
                painter.drawText(QRect(margin_x + pt(8), y + pt(4) + met_line_h, content_w - pt(16), met_line_h), Qt.AlignLeft | Qt.AlignVCenter, m2)
                y += met_bar_h + pt(5)

                if not rid:
                    # Cross-engine fallback for raw vLLM/WarpGrid/llama.cpp log rows
                    slot_desc = rec.get("prompt_label") or f"slot {rec.get('slot', 0)}"
                    info_txt = (
                        f"Engine-level log entry ({slot_desc}). "
                        "Route OpenAI clients through spark-gateway (http://127.0.0.1:4000/v1) to capture full prompts, "
                        "conversation turns, reasoning, and tool calls."
                    )
                    draw_section_box("ENGINE LOG ENTRY", info_txt, "#64748b", "#94a3b8", row_label_for_cont=row_tag)
                    y += pt(5)
                    continue

                # Live In-Flight Activity section if streaming
                if fin == "streaming":
                    phase = str(rec.get("live_phase") or "prefilling").upper()
                    ltool = str(rec.get("live_tool") or "")
                    lsnip = str(rec.get("live_snippet") or "")
                    ltopic = str(rec.get("prompt_topic") or "")
                    live_lines = [f"Phase: {phase}" + (f" ({ltool})" if ltool else "")]
                    if ltopic:
                        live_lines.append(f"Topic: {ltopic}")
                    if lsnip:
                        live_lines.append(f"Live tail: {lsnip}")
                    draw_section_box("LIVE IN-FLIGHT STATUS AT CAPTURE", "\n".join(live_lines), "#38bdf8", "#e0f2fe", "#0c1724", row_label_for_cont=row_tag)

                # Latest User Prompt
                prompt_txt = rec.get("prompt_full") or rec.get("prompt_preview") or "(no user text content)"
                draw_section_box("LATEST USER PROMPT", _clip_text(prompt_txt, 3000), "#38bdf8", "#e2e8f0", row_label_for_cont=row_tag)

                # Tool Calls Invoked & Attached Schemas
                if tcalls or avail_tools:
                    tc_lines: list[str] = []
                    if tcalls:
                        for ti, tc in enumerate(tcalls, 1):
                            cid = f"  [{tc.get('id')}]" if tc.get("id") else ""
                            tc_lines.append(f"#{ti}  {tc.get('name', 'unknown')}{cid}")
                            raw_args = tc.get("arguments") or "{}"
                            try:
                                pretty = json.dumps(json.loads(raw_args), indent=2)
                            except Exception:
                                pretty = str(raw_args)
                            for pl in _clip_text(pretty, 3500).splitlines():
                                tc_lines.append("    " + pl)
                            if ti < len(tcalls):
                                tc_lines.append("")
                    else:
                        tc_lines.append("No tool calls were invoked in this turn.")
                    if avail_tools:
                        if tc_lines:
                            tc_lines.append("")
                        tc_lines.append(f"Attached schemas ({len(avail_tools)}): " + ", ".join(avail_tools))
                    draw_section_box(
                        f"TOOL CALLS INVOKED ({len(tcalls)})  ·  ATTACHED SCHEMAS ({len(avail_tools)})",
                        "\n".join(tc_lines),
                        "#c084fc",
                        "#f3e8ff",
                        row_label_for_cont=row_tag,
                    )

                # Reasoning Preview (if captured)
                rtxt = (rec.get("reasoning_text") or "").strip()
                if rtxt:
                    draw_section_box(
                        f"REASONING TRACE ({r_chars:,} chars)",
                        _clip_text(rtxt, 1800),
                        "#fbbf24",
                        "#fef3c7",
                        row_label_for_cont=row_tag,
                    )

                # Assistant Output Preview (if captured)
                otxt = (rec.get("output_text") or "").strip()
                if otxt:
                    draw_section_box(
                        f"ASSISTANT OUTPUT ({o_chars:,} chars)",
                        _clip_text(otxt, 2400),
                        "#76b900",
                        "#ecfccb",
                        row_label_for_cont=row_tag,
                    )

                # Multi-turn conversation summary (compact overview when >1 turn captured)
                mtrace = rec.get("messages_trace") or []
                if len(mtrace) > 1:
                    t_lines = []
                    for mi, msg in enumerate(mtrace[:16], 1):
                        mrole = str(msg.get("role", "unknown")).upper()
                        extra = f" ({msg['name']})" if msg.get("name") else ""
                        mbody = " ".join(str(msg.get("content") or "").split())
                        if len(mbody) > 150:
                            mbody = mbody[:149] + "…"
                        mtcs = msg.get("tool_calls") or []
                        if mtcs:
                            tstr = ", ".join(str(x.get("name", "?")) for x in mtcs[:4])
                            mbody = (mbody + " " if mbody else "") + f"[called: {tstr}]"
                        t_lines.append(f"[{mi}/{len(mtrace)}] {mrole}{extra}: {mbody or '(empty)'}")
                    if len(mtrace) > 16:
                        t_lines.append(f"… (+{len(mtrace) - 16} additional turns)")
                    draw_section_box(
                        f"CONVERSATION TURNS SUMMARY ({len(mtrace)} messages)",
                        "\n".join(t_lines),
                        "#64748b",
                        "#cbd5e1",
                        row_label_for_cont=row_tag,
                    )

                y += pt(8)
        finally:
            painter.end()

    class PollWorker(QThread):
        updated = pyqtSignal(dict)

        def __init__(self, col: TelemetryCollector, sec: float):
            super().__init__()
            self.col = col
            self.interval = sec
            self.paused = False
            self._stop = False

        def run(self):
            while not self._stop:
                if not self.paused:
                    try:
                        snap = self.col.sample()
                        self.updated.emit(snap)
                    except Exception:
                        pass
                steps = max(1, int(self.interval * 10))
                for _ in range(steps):
                    if self._stop:
                        break
                    self.msleep(100)

        def stop(self):
            self._stop = True
            self.wait(1500)

    class GatewayActionWorker(QThread):
        finished_msg = pyqtSignal(bool, str)

        def __init__(self, action: str, model: str = ""):
            super().__init__()
            self.action = action
            self.model = model

        def run(self):
            key = _read_key()
            hdrs = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
            if self.action == "switch":
                path = "/spark/switch"
                body = {"model": self.model, "wait": False}
            else:
                path = "/spark/unload"
                body = {"force": False}
            req = urllib.request.Request(
                "http://127.0.0.1:4000" + path,
                data=json.dumps(body).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15.0) as r:
                    self.finished_msg.emit(True, f"{self.action} accepted ({r.status})")
            except urllib.error.HTTPError as e:
                raw = e.read().decode("utf-8", errors="replace")
                self.finished_msg.emit(False, f"HTTP {e.code}: {raw[:80]}")
            except Exception as exc:
                self.finished_msg.emit(False, str(exc))

    class MtpWaterfallWidget(QWidget):
        """Compact 5-bar speculative draft acceptance waterfall (P1..P5)."""

        def __init__(self):
            super().__init__()
            self.rates: list[float] = []
            self.setFixedHeight(26)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        def set_rates(self, rates: list[float]):
            self.rates = list(rates[:5])
            self.update()

        def paintEvent(self, event):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing, True)
            w, h = self.width(), self.height()
            if not self.rates:
                p.end()
                return
            n = len(self.rates)
            gap = 6
            bar_w = max(14, (w - gap * (n - 1)) / n)
            bar_h_max = h - 11
            colors = ["#00d4ff", "#22d3ee", "#38bdf8", "#818cf8", "#a855f7"]
            p.setFont(QFont("Monospace", 7, QFont.Bold))
            for i, pct in enumerate(self.rates):
                x = i * (bar_w + gap)
                # Track background
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#1e293b"))
                p.drawRoundedRect(QRectF(x, 0, bar_w, bar_h_max), 3, 3)
                # Fill bar
                fh = max(2.0, bar_h_max * min(1.0, max(0.0, pct / 100.0)))
                c = QColor(colors[i % len(colors)])
                p.setBrush(c)
                p.drawRoundedRect(QRectF(x, bar_h_max - fh, bar_w, fh), 3, 3)
                # Label underneath
                p.setPen(QColor("#94a3b8"))
                lbl = f"{pct:.0f}%"
                tw = p.fontMetrics().horizontalAdvance(lbl)
                p.drawText(int(x + (bar_w - tw) / 2), h - 1, lbl)
            p.end()

    class InfoBadge(QPushButton):
        """Crisp vector-painted circled 'i' badge with hover halo & Learn-mode glow."""

        def __init__(self, key: str, accent: str, short_tip: str, on_open, parent=None):
            super().__init__(parent)
            self.guide_key = key
            self._accent = QColor(accent)
            self._hovered = False
            self._glow_level = 0.0
            self._learn_active = False
            self.setFixedSize(20, 20)
            self.setCursor(Qt.PointingHandCursor)
            self.setFocusPolicy(Qt.NoFocus)
            self.setFlat(True)
            self.setToolTip(f"{short_tip}\nClick ⓘ for live plain-English guide")
            self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0; }")
            self.clicked.connect(lambda: on_open(self.guide_key, self))

        def set_learn_glow(self, active: bool, phase: float = 0.7):
            self._learn_active = active
            self._glow_level = phase if active else 0.0
            self.update()

        def enterEvent(self, event):
            self._hovered = True
            self.update()
            super().enterEvent(event)

        def leaveEvent(self, event):
            self._hovered = False
            self.update()
            super().leaveEvent(event)

        def paintEvent(self, _event):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing, True)
            w, h = self.width(), self.height()
            cx, cy = w / 2.0, h / 2.0
            c = self._accent

            glow = 1.0 if self._hovered else (self._glow_level if self._learn_active else 0.0)
            if glow > 0.02:
                grad = QRadialGradient(cx, cy, w * 0.52)
                grad.setColorAt(0.0, QColor(c.red(), c.green(), c.blue(), int(125 * glow)))
                grad.setColorAt(0.62, QColor(c.red(), c.green(), c.blue(), int(70 * glow)))
                grad.setColorAt(1.0, QColor(c.red(), c.green(), c.blue(), 0))
                p.setPen(Qt.NoPen)
                p.setBrush(grad)
                p.drawEllipse(QPointF(cx, cy), w * 0.50, h * 0.50)

            r = 6.8
            fill_alpha = 65 if self._hovered else (42 if self._learn_active else 16)
            ring_alpha = 245 if self._hovered else (220 if self._learn_active else 125)
            p.setBrush(QColor(c.red(), c.green(), c.blue(), fill_alpha))
            p.setPen(QPen(QColor(c.red(), c.green(), c.blue(), ring_alpha), 1.35 if glow > 0.02 else 1.1))
            p.drawEllipse(QPointF(cx, cy), r, r)

            # Crisp vector 'i' (dot + stem)
            ink = QColor("#f8fafc") if (self._hovered or self._learn_active) else QColor(c.red(), c.green(), c.blue(), 210)
            p.setPen(Qt.NoPen)
            p.setBrush(ink)
            p.drawEllipse(QPointF(cx, cy - 2.9), 1.05, 1.05)
            p.drawRoundedRect(QRectF(cx - 0.9, cy - 0.8, 1.8, 4.7), 0.7, 0.7)
            p.end()

    def build_metric_guide(key: str, snap: dict) -> dict:
        """Return plain-English explanation + live cluster readout for any dashboard tile."""
        wg = snap.get("warpgrid") or {}
        gpu = snap.get("gpu") or {}
        cg = snap.get("cluster_gpu") or {}
        s1g = cg.get("s1") or gpu or {}
        s2g = cg.get("s2") or {}
        mem = snap.get("memory") or {}
        cm = snap.get("cluster_memory") or {}
        comb = cm.get("combined") or mem
        s1m = cm.get("s1") or mem
        s2m = cm.get("s2") or {}
        rdma = snap.get("rdma") or []
        ps = snap.get("prompt_stats") or {}
        engine = str(wg.get("engine") or "inference engine")
        model = str(wg.get("model") or "active model")

        if key == "kpi_decode":
            live_tps = float(wg.get("live_tps") or 0.0)
            avg_tps = float(wg.get("decode_tps") or 0.0)
            pre_tps = float(wg.get("prefill_tps") or 0.0)
            ms_tok = float(wg.get("itl_ms") or ((1000.0 / avg_tps) if avg_tps > 0.1 else 0.0))
            if live_tps > 0.2:
                wps = live_tps * 0.75
                mult = max(1.0, wps / 4.5)
                live_s = (
                    f"Typing at {live_tps:.1f} tokens/sec (~{wps:.0f} words/sec — about {mult:.1f}× normal reading speed). "
                    f"Session average is {avg_tps:.1f} t/s ({ms_tok:.0f} ms/token)"
                    + (f", and prompt reading speed is {fmt_k(int(pre_tps))}/s." if pre_tps >= 100 else ".")
                )
            else:
                live_s = (
                    f"Idle right now (0.0 t/s — waiting for your next prompt). "
                    f"Session average so far: {avg_tps:.1f} t/s"
                    + (f" ({ms_tok:.0f} ms/token)." if ms_tok > 0 else ".")
                )
            return {
                "title": "Decode Speed",
                "tagline": "How fast the AI is typing answers right now",
                "accent": "#76b900",
                "intro": "A token is a chunk of text — roughly ¾ of an English word (100 tokens ≈ 75 words). Decode speed measures how many tokens the AI writes every second.",
                "live": live_s,
                "items": [
                    ("Big number (t/s)", "Live typing speed right now. Human reading speed is ~5 words/sec (~7 t/s)."),
                    ("Avg", "Overall average typing speed across this server session."),
                    ("ms/t", "Milliseconds spent generating each token (lower is snappier)."),
                    ("Pre (K/s)", "Prefill speed — how fast the GPUs read your prompt in parallel before replying."),
                ],
                "healthy": "20+ t/s feels fast and smooth; 40–70 t/s is blazing. Speed naturally dips a bit in very long 100K+ token chats.",
            }

        if key == "kpi_spec":
            mean_a = float(wg.get("spec_mean_a") or 0.0)
            ar = float(wg.get("spec_accept_pct") or 0.0)
            tot_out = int(wg.get("gen_tokens_total") or 0)
            pos = wg.get("spec_pos_rates") or []
            if mean_a > 1.0:
                p1 = f" Position 1 guesses right {pos[0]:.0f}% of the time." if pos else ""
                live_s = (
                    f"Producing {mean_a:.2f} tokens per GPU step (~{mean_a:.1f}× faster than standard 1-token decoding) "
                    f"with {ar:.1f}% overall draft acceptance across {fmt_k(tot_out)} output tokens.{p1}"
                )
            else:
                live_s = (
                    f"Standard 1-token-per-step decoding active on {model} ({engine}). "
                    f"Total generated so far: {fmt_k(tot_out)} tokens."
                )
            return {
                "title": "Speculation (MTP / Draft Turbo)",
                "tagline": "Built-in speed turbo that predicts multiple tokens at once",
                "accent": "#00d4ff",
                "intro": "Normally an AI writes 1 token per GPU pass. Speculative decoding (like MTP) guesses up to 5 tokens ahead and verifies them together — giving free speed with identical answer quality.",
                "live": live_s,
                "items": [
                    ("X.XX /step", "Average tokens accepted per GPU pass. 3.4/step ≈ 3.4× speedup over 1.0/step."),
                    ("Accept %", "Percentage of guessed tokens accepted across all look-ahead slots."),
                    ("out", "Total tokens written by the AI since this model started (~0.75 words each)."),
                    ("5 mini-bars", "Accuracy of each guessed step ahead (1st guess is highest, tapering smoothly to 5th)."),
                ],
                "healthy": "2.0–4.0 /step with a smooth downward staircase across the 5 bars is textbook healthy. Code & JSON often spike even higher!",
            }

        if key == "kpi_slots":
            act = int(wg.get("active_slots") or 0)
            mx = int(wg.get("max_slots") or 1)
            kv_pct = float(wg.get("kv_pct") or 0.0)
            kv_used = int(wg.get("kv_tokens") or 0)
            kv_cap = int(wg.get("kv_cap") or 0)
            reqs = int(wg.get("requests_total") or 0)
            preempt = int(wg.get("preemptions") or 0)
            live_s = (
                f"{act} of {mx} concurrent slot(s) busy right now. Short-term KV scratchpad is {kv_pct:.1f}% full "
                f"({fmt_k(kv_used)} / {fmt_k(kv_cap)} tokens) across {reqs} completed requests with {preempt} preemptions."
            )
            return {
                "title": "Slots & KV Cache",
                "tagline": "Active chats and the AI's short-term working memory",
                "accent": "#a855f7",
                "intro": "Slots show how many requests are running at the same time. KV Cache is the AI's short-term scratchpad holding your conversation history in memory so it remembers every detail.",
                "live": live_s,
                "items": [
                    ("X/Y slots", "Currently active requests out of max simultaneous slots configured."),
                    ("KV used / max (%)", "How many tokens of working memory are held right now out of the total pool."),
                    ("r (requests)", "Total requests finished since this model booted."),
                    ("pre (preemptions)", "Requests temporarily paused because KV memory hit 100% (should stay 0)."),
                ],
                "healthy": "KV under 80% and 0 preemptions means plenty of headroom. Even a 200K-token chat uses only ~10% of a 1.98M FP8 KV pool.",
            }

        if key == "kpi_cache":
            hit = float(wg.get("prefix_hit_pct") or 0.0)
            p_new = int(ps.get("prompt_computed_tok") or 0)
            p_hit = int(ps.get("prompt_cached_tok") or 0)
            p_tot = p_new + p_hit
            avg_p = int(ps.get("avg_prompt_tok") or 0)
            saved_s = float(ps.get("prefill_saved_s") or 0.0)
            saved_part = f" (~{saved_s:.0f}s of prefill saved)" if saved_s >= 1.0 else ""
            live_s = (
                f"{hit:.1f}% prefix cache hit rate! Out of {fmt_k(p_tot)} prompt tokens received, the cluster reused "
                f"{fmt_k(p_hit)} cached tokens{saved_part} and only computed {fmt_k(p_new)} new tokens (avg prompt: {fmt_k(avg_p)})."
                if p_tot > 0 else
                "No prompts processed yet in this session — hit rate will climb as soon as multi-turn chats begin."
            )
            return {
                "title": "Prompt & Prefix Cache",
                "tagline": "How much re-reading the AI skips on follow-up messages",
                "accent": "#22c55e",
                "intro": "Every follow-up message resends the entire chat history. Prefix Caching saves the math from earlier turns so the GPU jumps straight to your newest message instead of re-reading from page 1.",
                "live": live_s,
                "items": [
                    ("XX.X% hit", "Share of all prompt tokens served straight from cache (higher = faster first token)."),
                    ("Avg (K)", "Average prompt size sent to the model, including chat history and tool definitions."),
                    ("new / hit", "Newly computed tokens vs. tokens reused instantly from cache."),
                ],
                "healthy": "70–95%+ hit rate during multi-turn chats or coding agents is awesome — it saves minutes of GPU work.",
            }

        if key == "kpi_gpu":
            tot_w = float(cg.get("total_power_w") or s1g.get("power_w") or 0.0)
            tpw = float(cg.get("tok_per_watt") or 0.0)
            s1_clk = float(s1g.get("clock_mhz") or 0.0)
            s2_clk = float(s2g.get("clock_mhz") or 0.0)
            s1_t = float(s1g.get("temp_c") or 0.0)
            s2_t = float(s2g.get("temp_c") or 0.0)
            s1_u = float(s1g.get("util_pct") or 0.0)
            s2_u = float(s2g.get("util_pct") or 0.0)
            throttled = bool(cg.get("s1_throttled") or cg.get("s2_throttled"))
            status_note = (
                "WATCH OUT: A GPU clock dipped below 1800 MHz while busy (possible thermal throttle)."
                if throttled else
                "Full boost clocks and cool temperatures — operating in its sweet spot."
            )
            s2_part = f" · Spark 2: {s2_clk:.0f} MHz at {s2_t:.0f}°C ({s2_u:.0f}% load)" if s2g else ""
            live_s = (
                f"Drawing {tot_w:.0f}W combined ({tpw:.2f} tok/W). "
                f"Spark 1: {s1_clk:.0f} MHz at {s1_t:.0f}°C ({s1_u:.0f}% load){s2_part}. {status_note}"
            )
            return {
                "title": "Cluster GPUs & Power",
                "tagline": "Engine RPM, combined wattage, efficiency & heat guard",
                "accent": "#f59e0b",
                "intro": "Tracks both GB10 GPUs working together — how much electrical power they draw, how efficiently they turn watts into tokens, and whether they stay cool at full clock speed.",
                "live": live_s,
                "items": [
                    ("XXW", "Combined live GPU power draw of Spark 1 + Spark 2 (75–90W is like one bright lightbulb)."),
                    ("t/W", "Efficiency: tokens generated per watt of electricity right now."),
                    ("S1 / S2 MHz", "Live GPU clock speeds (~2400–2550 MHz is full boost)."),
                    ("S1 / S2 °C", "Live chip temperatures. Orange bar below shows average GPU load %."),
                ],
                "healthy": "Under 80°C and >2200 MHz while busy is ideal. Card turns red automatically if either GPU throttles below 1800 MHz under load.",
            }

        if key == "kpi_mem":
            used = float(comb.get("used_gib") or 0.0)
            tot = float(comb.get("total_gib") or 1.0)
            free = float(comb.get("avail_gib") or max(0.0, tot - used))
            s1_av = float(s1m.get("avail_gib") or 0.0)
            s2_av = float(s2m.get("avail_gib") or 0.0)
            swp = float(comb.get("swap_used_gib") or 0.0)
            node_part = f"S1 {s1_av:.1f} GiB, S2 {s2_av:.1f} GiB" if s2m else f"local {s1_av:.1f} GiB"
            live_s = (
                f"{used:.1f} / {tot:.0f} GiB allocated ({free:.1f} GiB free OS headroom: "
                f"{node_part}; swap {swp:.1f} GiB). High allocation is expected while a model is loaded."
            )
            return {
                "title": "Cluster Memory",
                "tagline": "Combined unified RAM across both DGX Spark nodes",
                "accent": "#38bdf8",
                "intro": "Each DGX Spark has ~121.7 GiB of unified memory shared by CPU and GPU (243 GiB combined). Inference engines deliberately pre-reserve most RAM at startup for model weights + KV cache.",
                "live": live_s,
                "items": [
                    ("Used / Total GiB", "Combined allocated RAM across Spark 1 and Spark 2."),
                    ("Free (S1 · S2)", "Unclaimed OS headroom left on each machine for apps, browser, and desktop."),
                    ("Swp (Swap)", "Idle background OS memory parked on fast NVMe SSD so active AI stays in RAM."),
                ],
                "healthy": "90–95% used while a huge model is loaded is completely normal! Just keep >2–3 GiB free per node so the desktop stays responsive.",
            }

        if key == "graph_tps":
            live_tps = float(wg.get("live_tps") or 0.0)
            avg_tps = float(wg.get("decode_tps") or 0.0)
            return {
                "title": "Inference Throughput Graph",
                "tagline": "Typing speed over time (green live curve vs. blue average)",
                "accent": "#76b900",
                "intro": "Plots tokens/second over your selected time window (1m, 5m, or 15m) so you can spot fast bursts, prompt-reading pauses, or slowdowns as conversations grow.",
                "live": f"Current green curve: {live_tps:.1f} t/s vs. cyan session average line at {avg_tps:.1f} t/s.",
                "items": [
                    ("Green curve (Live)", "Real-time generation speed second by second. Drops to 0 between replies or during prefill."),
                    ("Cyan line (Avg)", "Running session average speed — useful baseline to compare against."),
                    ("Peak", "Fastest burst recorded inside the visible time window."),
                ],
                "healthy": "Spikes during replies and flat 0 between prompts are normal. Use 5m or 15m in the header to view longer runs.",
            }

        if key == "graph_gpu":
            s1_u = float(s1g.get("util_pct") or 0.0)
            s2_u = float(s2g.get("util_pct") or 0.0)
            s1_t = float(s1g.get("temp_c") or 0.0)
            s2_t = float(s2g.get("temp_c") or 0.0)
            diff = abs(s1_u - s2_u)
            bal = "Perfectly balanced across both GPUs." if diff <= 10 else f"Split load ({diff:.0f}% gap — normal for 1-node models)."
            return {
                "title": "Dual-Node GPU & Thermals Graph",
                "tagline": "Verifies both Sparks share the work evenly and stay cool",
                "accent": "#22c55e",
                "intro": "Shows GPU workload (%) and chip temperature (°C) for both Spark 1 and Spark 2 on the same 0–100 scale so you can verify dual-node teamwork at a glance.",
                "live": f"Load: S1 {s1_u:.0f}% / S2 {s2_u:.0f}% ({bal}) Temps: S1 {s1_t:.0f}°C / S2 {s2_t:.0f}°C.",
                "items": [
                    ("S1% / S2%", "GPU utilization on Spark 1 (green) and Spark 2 (cyan). Should move in lockstep on 2-node models."),
                    ("S1°C / S2°C", "GPU temperatures (amber / rose). Steady plateau in the 60s–70s means cooling is keeping up."),
                ],
                "healthy": "Both lines near 90–100% during generation = zero bottleneck. Temps staying below 82°C = cool and healthy.",
            }

        if key == "graph_rdma":
            r0 = (float(rdma[0].get("rx_mbs", 0)) + float(rdma[0].get("tx_mbs", 0))) if len(rdma) > 0 else 0.0
            r1 = (float(rdma[1].get("rx_mbs", 0)) + float(rdma[1].get("tx_mbs", 0))) if len(rdma) > 1 else 0.0
            tot_mb = r0 + r1
            return {
                "title": "Dual-Rail RoCE Bandwidth Graph",
                "tagline": "High-speed 200G DAC cable traffic connecting Spark 1 & Spark 2",
                "accent": "#00d4ff",
                "intro": "When a model is split across 2 Sparks, both GPUs sync math dozens of times per token over your 200GbE direct-attach cable using two parallel RDMA rails (Rail 0 & Rail 1).",
                "live": f"Moving {tot_mb:.1f} MB/s across the DAC right now (Rail 0: {r0:.1f} MB/s · Rail 1: {r1:.1f} MB/s).",
                "items": [
                    ("Rail 0 & Rail 1", "The two PCIe Socket-Direct paths sharing your single 200G DAC cable."),
                    ("Overlapping curves", "When cyan and purple sit right on top of each other, traffic is evenly balanced across both rails!"),
                    ("Peak MB/s", "Highest burst throughput across the cable in the visible window (spikes big during prompt prefill)."),
                ],
                "healthy": "Rail 0 ≈ Rail 1 with 0 errors means Dual-Rail RoCE is working optimally. Flat 0 MB/s when idle is normal.",
            }

        if key == "graph_mem":
            used = float(comb.get("used_gib") or 0.0)
            kv_k = float(wg.get("kv_tokens") or 0.0) / 1000.0
            return {
                "title": "Cluster Memory & KV Context Graph",
                "tagline": "Watches for RAM leaks and tracks active conversation size",
                "accent": "#38bdf8",
                "intro": "Plots total combined RAM used (blue) alongside active KV cache size in thousands of tokens (amber) over time.",
                "live": f"Combined RAM is steady at {used:.1f} GiB while active KV context holds {kv_k:.1f}K tokens.",
                "items": [
                    ("RAM GiB (blue)", "Total memory used across both Sparks. Should stay rock-steady flat once a model is loaded."),
                    ("KV K-tok (amber)", "Active conversation context in thousands of tokens (rises as chats grow, drops when idle/evicted)."),
                ],
                "healthy": "A flat blue line means zero memory leaks. An amber line that rises during long sessions and drops after is normal.",
            }

        if key == "panel_health":
            svcs = snap.get("services") or {}
            up_cnt = sum(1 for v in svcs.values() if v == "active")
            tot_cnt = len(svcs)
            errs = sum(int(i.get("errors", 0)) for i in rdma)
            return {
                "title": "RoCE, Node Health & Services",
                "tagline": "Hardware vitals, network error counter, services & SSD space",
                "accent": "#38bdf8",
                "intro": "Your bottom-left hardware checklist: verifies both DAC cable rails have zero packet errors, compares Spark 1 vs Spark 2 vitals, and checks every background service.",
                "live": f"{up_cnt}/{tot_cnt} tracked services running · RDMA hardware errors: {errs}.",
                "items": [
                    ("rocep1s0f0 / roceP2p1s0f0", "Your two 100G RDMA rails (RX = receive, TX = transmit, err=0 means clean cable)."),
                    ("S1 / S2 lines", "Side-by-side memory, free headroom, GPU load, temperature, and wattage per node."),
                    ("Green / gray dots", "Live status of Open WebUI, Caddy HTTPS proxy, spark-gateway, Codex tunnel, and active model container."),
                    ("NVMe Storage", "Free SSD space for downloading/storing additional local AI models."),
                ],
                "healthy": "err=0 on both RDMA rails, green dots on open-webui / caddy / spark-gateway + your active engine container.",
            }

        # panel_activity
        avg_in = int(ps.get("avg_prompt_tok") or 0)
        avg_out = int(ps.get("avg_gen_tok") or 0)
        t_inv = int(ps.get("tool_calls") or 0)
        recent = snap.get("recent") or []
        live_req = next((r for r in recent if r.get("finish") == "streaming"), None)
        if live_req:
            lphase = str(live_req.get("live_phase") or "working").upper()
            ltool = f" ({live_req.get('live_tool')})" if live_req.get("live_tool") else ""
            live_s = f"ACTIVE RIGHT NOW: {lphase}{ltool}. Click the glowing LIVE banner or any table row to inspect the full prompt, reasoning, and tool JSON!"
        else:
            live_s = (
                f"Captured {len(recent)} recent turn(s) in RAM (avg {fmt_k(avg_in)} in / {fmt_k(avg_out)} out · {t_inv} tool calls). "
                "Click ANY row in the table to open the 4-tab Request Inspector!"
            )
        return {
            "title": "Prompt Analytics & Live Activity",
            "tagline": "See what the AI is doing right now + inspect any past turn",
            "accent": "#c084fc",
            "intro": "Shows real-time prompt statistics, a LIVE NOW status strip telling you what the model is doing at this exact second (reading, thinking, calling a tool, or writing), and a clickable history of recent turns.",
            "live": live_s,
            "items": [
                ("LIVE NOW strip", "Shows PREFILLING, THINKING, CALLING <tool>, or WRITING in real time while a prompt runs."),
                ("Prompt / Tools column", "Prompt token size + any ⚡ tool calls the model triggered (purple)."),
                ("TTFT / Pre", "Time To First Token — how long you waited before the first word appeared."),
                ("Click any row", "Opens the full prompt, tool call JSON arguments, reasoning trace, and output (in-RAM only, private)."),
            ],
            "healthy": "Low TTFT (<1–2s on cached chats) and clicking PDF exports both Page 1 + all expanded rows automatically.",
        }

    class MetricGuidePopover(QFrame):
        """Frameless dark-glass floating popover explaining a tile with live cluster numbers."""

        def __init__(self, guide: dict, parent=None):
            super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
            self.setAttribute(Qt.WA_TranslucentBackground, True)
            self._accent = guide.get("accent", "#38bdf8")
            self.setFixedWidth(452)

            outer = QVBoxLayout(self)
            outer.setContentsMargins(6, 6, 6, 6)

            card = QFrame()
            card.setObjectName("GuideGlassCard")
            card.setStyleSheet(
                f"QFrame#GuideGlassCard {{ background: #0e1623; border: 1.5px solid {self._accent}; "
                f"border-radius: 12px; }}"
            )
            lay = QVBoxLayout(card)
            lay.setContentsMargins(15, 13, 15, 13)
            lay.setSpacing(8)

            # Header row
            hdr = QHBoxLayout()
            hdr.setSpacing(8)
            dot = QLabel("ⓘ")
            dot.setStyleSheet(f"background: transparent; color: {self._accent}; font-size: 16px; font-weight: 800; border: none;")
            title_box = QVBoxLayout()
            title_box.setContentsMargins(0, 0, 0, 0)
            title_box.setSpacing(2)
            lbl_t = QLabel(str(guide["title"]).upper())
            lbl_t.setStyleSheet("background: transparent; color: #f8fafc; font-size: 12px; font-weight: 800; letter-spacing: 0.7px; border: none;")
            lbl_tag = QLabel(str(guide["tagline"]))
            lbl_tag.setStyleSheet(f"background: transparent; color: {self._accent}; font-size: 11px; font-weight: 600; border: none;")
            title_box.addWidget(lbl_t)
            title_box.addWidget(lbl_tag)
            title_box.addStretch(1)

            btn_x = QPushButton("×")
            btn_x.setFixedSize(22, 22)
            btn_x.setCursor(Qt.PointingHandCursor)
            btn_x.setStyleSheet(
                "QPushButton { background: #182334; color: #94a3b8; border: 1px solid #26354a; "
                "border-radius: 11px; font-size: 14px; font-weight: 700; padding: 0; }"
                "QPushButton:hover { background: #24344c; color: #f8fafc; }"
            )
            btn_x.clicked.connect(self.close)
            hdr.addWidget(dot, alignment=Qt.AlignTop)
            hdr.addLayout(title_box, stretch=1)
            hdr.addWidget(btn_x, alignment=Qt.AlignTop)
            lay.addLayout(hdr)

            # Plain-English intro
            lbl_intro = QLabel(str(guide["intro"]))
            lbl_intro.setWordWrap(True)
            lbl_intro.setStyleSheet("background: transparent; color: #cbd5e1; font-size: 11px; line-height: 1.35; border: none;")
            lay.addWidget(lbl_intro)

            # Live right now box
            live_box = QFrame()
            live_box.setStyleSheet(
                f"QFrame {{ background: #131f30; border: 1px solid #243750; border-left: 3px solid {self._accent}; border-radius: 7px; }}"
            )
            lb_lay = QVBoxLayout(live_box)
            lb_lay.setContentsMargins(10, 7, 10, 7)
            lb_lay.setSpacing(3)
            lb_hdr = QLabel("RIGHT NOW ON YOUR CLUSTER")
            lb_hdr.setStyleSheet(f"background: transparent; color: {self._accent}; font-size: 9px; font-weight: 800; letter-spacing: 0.9px; border: none;")
            lb_txt = QLabel(str(guide["live"]))
            lb_txt.setWordWrap(True)
            lb_txt.setStyleSheet("background: transparent; color: #f1f5f9; font-size: 11px; font-weight: 500; border: none;")
            lb_lay.addWidget(lb_hdr)
            lb_lay.addWidget(lb_txt)
            lay.addWidget(live_box)

            # Bullet breakdown
            items_html = []
            for k_lbl, k_desc in guide.get("items") or []:
                items_html.append(
                    f"<div style='margin-bottom:4px;'><span style='color:#f8fafc; font-weight:700;'>• {k_lbl}:</span> "
                    f"<span style='color:#cbd5e1;'>{k_desc}</span></div>"
                )
            lbl_items = QLabel("".join(items_html))
            lbl_items.setTextFormat(Qt.RichText)
            lbl_items.setWordWrap(True)
            lbl_items.setStyleSheet("background: transparent; font-size: 11px; border: none;")
            lay.addWidget(lbl_items)

            # Healthy tip strip
            tip_box = QFrame()
            tip_box.setStyleSheet("QFrame { background: #0f2419; border: 1px solid #1d4a30; border-radius: 7px; }")
            tb_lay = QHBoxLayout(tip_box)
            tb_lay.setContentsMargins(9, 6, 9, 6)
            lbl_tip = QLabel(f"<span style='color:#76b900; font-weight:800;'>What's healthy:</span> <span style='color:#d1fae5;'>{guide['healthy']}</span>")
            lbl_tip.setTextFormat(Qt.RichText)
            lbl_tip.setWordWrap(True)
            lbl_tip.setStyleSheet("background: transparent; font-size: 11px; border: none;")
            tb_lay.addWidget(lbl_tip)
            lay.addWidget(tip_box)

            outer.addWidget(card)
            self.adjustSize()

        def show_anchored(self, anchor: QWidget):
            self.adjustSize()
            gpos = anchor.mapToGlobal(QPoint(0, anchor.height()))
            pw, ph = self.width(), self.height()
            screen = QApplication.screenAt(gpos) or QApplication.primaryScreen()
            avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)

            # Prefer below-left of badge so popover sits inside the tile/dashboard cleanly
            x = gpos.x() - pw + anchor.width() + 10
            y = gpos.y() + 6
            if x < avail.left() + 8:
                x = gpos.x() - 10
            if x + pw > avail.right() - 8:
                x = avail.right() - pw - 8
            if y + ph > avail.bottom() - 8:
                y = anchor.mapToGlobal(QPoint(0, 0)).y() - ph - 6
            if y < avail.top() + 8:
                y = avail.top() + 8
            self.move(x, y)
            self.show()

    class SmoothGraphWidget(QFrame):
        def __init__(self, title: str, unit: str, series_spec: list[tuple[str, str]],
                     fixed_max: float | None = None, history: int = 900, window: int = 60,
                     show_peak: bool = True, info_badge: InfoBadge | None = None):
            super().__init__()
            self.title = title
            self.unit = unit
            self.series_spec = series_spec
            self.fixed_max = fixed_max
            self.history = history
            self.window = window
            self.show_peak = show_peak
            self.info_badge = info_badge
            self.data: list[deque[float]] = [deque(maxlen=history) for _ in series_spec]
            self.setMinimumHeight(180)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.setObjectName("GraphCard")
            if self.info_badge is not None:
                self.info_badge.setParent(self)
                self.info_badge.show()

        def resizeEvent(self, event):
            super().resizeEvent(event)
            if self.info_badge is not None:
                self.info_badge.move(self.width() - self.info_badge.width() - 8, 8)

        def set_window(self, pts: int):
            self.window = max(10, min(self.history, int(pts)))
            self.update()

        def push(self, values: list[float]):
            for i, v in enumerate(values):
                if i < len(self.data):
                    self.data[i].append(float(v))
            self.update()

        def paintEvent(self, event):
            super().paintEvent(event)
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing, True)
            w, h = self.width(), self.height()

            # Slice visible window
            vis = [list(d)[-self.window:] for d in self.data]

            # Header inside card
            p.setPen(QColor("#e2e8f0"))
            p.setFont(QFont("Sans Serif", 10, QFont.Bold))
            p.drawText(14, 24, self.title)

            # Legend + live values (+ peak of primary series) on right (leave room for ⓘ badge)
            rx = w - (36 if self.info_badge is not None else 14)
            p.setFont(QFont("Monospace", 8, QFont.Bold))
            if self.show_peak and vis and vis[0]:
                pk = max(vis[0])
                pk_lbl = f"Peak {pk:.1f}{self.unit}"
                tw = p.fontMetrics().horizontalAdvance(pk_lbl)
                rx -= tw
                p.setPen(QColor("#64748b"))
                p.drawText(rx, 24, pk_lbl)
                rx -= 14

            for idx in range(len(self.series_spec) - 1, -1, -1):
                name, col_hex = self.series_spec[idx]
                val = vis[idx][-1] if vis[idx] else 0.0
                label = f"{name}: {val:.1f}{self.unit}"
                tw = p.fontMetrics().horizontalAdvance(label)
                rx -= tw
                p.setPen(QColor(col_hex))
                p.drawText(rx, 24, label)
                rx -= 12

            # Plot bounds
            left, top, right, bottom = 46, 38, w - 14, h - 18
            pw, ph = max(10, right - left), max(10, bottom - top)

            obs_max = max((max(d) for d in vis if d), default=1.0)
            if self.fixed_max is not None:
                ymax = max(self.fixed_max, obs_max * 1.05)
            else:
                ymax = max(5.0, obs_max * 1.22)

            grid_pen = QPen(QColor("#1e293b"), 1, Qt.DashLine)
            p.setFont(QFont("Monospace", 8))
            for step in range(5):
                frac = step / 4.0
                y = bottom - frac * ph
                p.setPen(grid_pen)
                p.drawLine(int(left), int(y), int(right), int(y))
                p.setPen(QColor("#64748b"))
                val_lbl = ymax * frac
                lbl = f"{val_lbl:.0f}" if ymax >= 10 else f"{val_lbl:.1f}"
                p.drawText(6, int(y + 4), lbl)

            for idx, (_, col_hex) in enumerate(self.series_spec):
                pts_vals = vis[idx]
                if len(pts_vals) < 2:
                    continue
                n = len(pts_vals)
                step_x = pw / max(1, self.window - 1)
                start_x = right - (n - 1) * step_x
                coords = [
                    QPointF(start_x + i * step_x, bottom - min(1.0, max(0.0, v / ymax)) * ph)
                    for i, v in enumerate(pts_vals)
                ]

                line_path = QPainterPath()
                line_path.moveTo(coords[0])
                for i in range(1, len(coords)):
                    mid = QPointF((coords[i - 1].x() + coords[i].x()) / 2.0, (coords[i - 1].y() + coords[i].y()) / 2.0)
                    line_path.quadTo(coords[i - 1], mid)
                line_path.lineTo(coords[-1])

                # Subtle fill for first two series (keeps 4-series GPU graph ultra-clean!)
                c = QColor(col_hex)
                if idx < 2:
                    fill_path = QPainterPath(line_path)
                    fill_path.lineTo(coords[-1].x(), bottom)
                    fill_path.lineTo(coords[0].x(), bottom)
                    fill_path.closeSubpath()
                    grad = QLinearGradient(0, top, 0, bottom)
                    alpha_top = 68 if len(self.series_spec) <= 2 else 36
                    grad.setColorAt(0.0, QColor(c.red(), c.green(), c.blue(), alpha_top))
                    grad.setColorAt(1.0, QColor(c.red(), c.green(), c.blue(), 3))
                    p.fillPath(fill_path, grad)

                pen = QPen(c, 2.1 if idx < 2 else 1.7)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setBrush(Qt.NoBrush)
                p.setPen(pen)
                p.drawPath(line_path)

                last = coords[-1]
                p.setBrush(c)
                p.setPen(Qt.NoPen)
                p.drawEllipse(last, 3.4, 3.4)

            p.end()

    class KpiCard(QFrame):
        def __init__(
            self,
            title: str,
            accent: str,
            show_bar: bool = False,
            extra_widget: QWidget | None = None,
            info_badge: InfoBadge | None = None,
        ):
            super().__init__()
            self._accent = accent
            self.setObjectName("KpiCard")
            self._apply_accent(accent)
            lay = QVBoxLayout(self)
            lay.setContentsMargins(13, 9, 11, 9)
            lay.setSpacing(3)

            hdr_row = QHBoxLayout()
            hdr_row.setContentsMargins(0, 0, 0, 0)
            hdr_row.setSpacing(4)
            self.lbl_title = QLabel(title.upper())
            self.lbl_title.setStyleSheet("background: transparent; color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1px; border: none;")
            hdr_row.addWidget(self.lbl_title)
            hdr_row.addStretch(1)
            if info_badge is not None:
                hdr_row.addWidget(info_badge)
            lay.addLayout(hdr_row)

            self.lbl_value = QLabel("—")
            self.lbl_value.setStyleSheet(f"background: transparent; color: {accent}; font-size: 21px; font-weight: 800; border: none;")
            self.lbl_sub = QLabel("")
            self.lbl_sub.setStyleSheet("background: transparent; color: #cbd5e1; font-size: 10px; border: none;")
            lay.addWidget(self.lbl_value)
            lay.addWidget(self.lbl_sub)

            self.bar: QProgressBar | None = None
            if show_bar:
                self.bar = QProgressBar()
                self.bar.setRange(0, 100)
                self.bar.setTextVisible(False)
                self.bar.setFixedHeight(5)
                self.bar.setStyleSheet(
                    f"QProgressBar {{ background: #1e293b; border: none; border-radius: 2px; }}"
                    f"QProgressBar::chunk {{ background: {accent}; border-radius: 2px; }}"
                )
                lay.addWidget(self.bar)
            if extra_widget is not None:
                lay.addWidget(extra_widget)

        def _apply_accent(self, accent: str):
            self.setStyleSheet(
                f"QFrame#KpiCard {{ background: #111822; border: 1px solid #1e293b; "
                f"border-top: 3px solid {accent}; border-radius: 10px; }}"
            )

        def set_alert(self, alert_color: str | None):
            c = alert_color or self._accent
            self._apply_accent(c)
            self.lbl_value.setStyleSheet(f"background: transparent; color: {c}; font-size: 21px; font-weight: 800; border: none;")

        def set_data(self, value: str, sub: str, pct: float | None = None):
            self.lbl_value.setText(value)
            self.lbl_sub.setText(sub)
            if self.bar is not None and pct is not None:
                self.bar.setValue(max(0, min(100, int(round(pct)))))

    class RequestInspectorDialog(QDialog):
        """4-tab interactive dark-mode inspector for full prompts, tool calls, reasoning & live traces."""

        def __init__(self, rec: dict, parent=None):
            super().__init__(parent)
            self._rec = dict(rec)
            self._fetch_full_trace()
            model = self._rec.get("model") or "Engine Log Entry"
            req_id = self._rec.get("req_id") or self._rec.get("time") or ""
            self.setWindowTitle(f"Request Inspector — {model} ({req_id})")
            self.resize(900, 680)
            self.setStyleSheet("""
                QDialog, QWidget { background: #0a0e14; color: #e2e8f0; font-family: 'Ubuntu', 'Sans Serif'; }
                QFrame#Tile { background: #111822; border: 1px solid #1e293b; border-radius: 8px; }
                QPlainTextEdit {
                    background: #0d131c; color: #e2e8f0; border: 1px solid #1e293b;
                    border-radius: 6px; padding: 7px; font-family: monospace; font-size: 11px;
                }
                QTabWidget::pane {
                    border: 1px solid #1e293b; border-radius: 8px; background: #0d131c; top: -1px;
                }
                QTabBar::tab {
                    background: #111822; color: #94a3b8; border: 1px solid #1e293b;
                    border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px;
                    padding: 6px 14px; margin-right: 4px; font-weight: 700; font-size: 11px;
                }
                QTabBar::tab:selected {
                    background: #172334; color: #38bdf8; border-color: #2b4c73;
                }
                QPushButton {
                    background: #172030; color: #e2e8f0; border: 1px solid #2b3b52;
                    border-radius: 6px; padding: 5px 14px; font-weight: 600; font-size: 11px;
                }
                QPushButton:hover { border-color: #38bdf8; }
                QCheckBox { color: #94a3b8; font-size: 11px; }
            """)

            lay = QVBoxLayout(self)
            lay.setContentsMargins(14, 12, 14, 12)
            lay.setSpacing(10)

            # Header strip
            top = QHBoxLayout()
            self.lbl_m = QLabel(f"⚡ {model}")
            self.lbl_m.setStyleSheet("color: #76b900; font-size: 15px; font-weight: 800;")
            ep = self._rec.get("endpoint") or "engine-log"
            self.lbl_ep = QLabel(f" {ep} ")
            self.lbl_ep.setStyleSheet("background: #172334; color: #38bdf8; border-radius: 5px; padding: 3px 8px; font-family: monospace; font-size: 11px;")
            self.lbl_fin = QLabel("")
            self.lbl_ts = QLabel(f"{self._rec.get('time', '')}  ·  {req_id}")
            self.lbl_ts.setStyleSheet("color: #64748b; font-size: 11px; font-family: monospace;")
            self.chk_redact = QCheckBox("Redact text")
            self.chk_redact.toggled.connect(self._render_all)

            top.addWidget(self.lbl_m)
            top.addWidget(self.lbl_ep)
            top.addWidget(self.lbl_fin)
            top.addStretch(1)
            top.addWidget(self.chk_redact)
            top.addWidget(self.lbl_ts)
            lay.addLayout(top)

            # 4 Metric tiles
            tiles = QHBoxLayout()
            tiles.setSpacing(8)
            self._tile_bodies: dict[str, QLabel] = {}

            def _mk_tile(key_id: str, title: str, accent: str) -> QFrame:
                f = QFrame()
                f.setObjectName("Tile")
                f.setStyleSheet(f"QFrame#Tile {{ background: #111822; border: 1px solid #1e293b; border-top: 2px solid {accent}; border-radius: 8px; }}")
                fl = QVBoxLayout(f)
                fl.setContentsMargins(10, 7, 10, 7)
                fl.setSpacing(3)
                t = QLabel(title)
                t.setStyleSheet("background: transparent; color: #94a3b8; font-size: 9px; font-weight: 700; letter-spacing: 1px;")
                b = QLabel("—")
                b.setWordWrap(True)
                b.setStyleSheet("background: transparent; color: #e2e8f0; font-family: monospace; font-size: 11px;")
                fl.addWidget(t)
                fl.addWidget(b)
                self._tile_bodies[key_id] = b
                return f

            tiles.addWidget(_mk_tile("tokens", "TOKENS", "#38bdf8"))
            tiles.addWidget(_mk_tile("timing", "TIMING & SPEED", "#76b900"))
            tiles.addWidget(_mk_tile("tools", "CONVERSATION & TOOLS", "#a855f7"))
            tiles.addWidget(_mk_tile("params", "SAMPLING PARAMS", "#f59e0b"))
            lay.addLayout(tiles)

            # 4 Tabs
            self.tabs = QTabWidget()

            # Tab 1: Overview & Tool Calls
            t1 = QWidget()
            t1_lay = QVBoxLayout(t1)
            t1_lay.setContentsMargins(10, 10, 10, 10)
            t1_lay.setSpacing(6)
            lp = QLabel("LATEST USER PROMPT (IN-RAM ONLY · NEVER SAVED TO DISK)")
            lp.setStyleSheet("color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1px;")
            self.txt_prompt = QPlainTextEdit()
            self.txt_prompt.setReadOnly(True)
            self.txt_prompt.setMaximumHeight(110)
            self.lbl_tc_hdr = QLabel("TOOL CALLS INVOKED")
            self.lbl_tc_hdr.setStyleSheet("color: #c084fc; font-size: 10px; font-weight: 700; letter-spacing: 1px;")
            self.txt_tools = QPlainTextEdit()
            self.txt_tools.setReadOnly(True)
            t1_lay.addWidget(lp)
            t1_lay.addWidget(self.txt_prompt)
            t1_lay.addWidget(self.lbl_tc_hdr)
            t1_lay.addWidget(self.txt_tools, stretch=2)
            self.tabs.addTab(t1, "Overview && Tool Calls")

            # Tab 2: Full Prompt & Conversation Turns
            t2 = QWidget()
            t2_lay = QVBoxLayout(t2)
            t2_lay.setContentsMargins(10, 10, 10, 10)
            self.txt_turns = QPlainTextEdit()
            self.txt_turns.setReadOnly(True)
            t2_lay.addWidget(self.txt_turns)
            self.tabs.addTab(t2, "Full Prompt && Turns")

            # Tab 3: Reasoning & Output
            t3 = QWidget()
            t3_lay = QVBoxLayout(t3)
            t3_lay.setContentsMargins(10, 10, 10, 10)
            t3_lay.setSpacing(6)
            lr = QLabel("REASONING / THINKING TRACE")
            lr.setStyleSheet("color: #38bdf8; font-size: 10px; font-weight: 700; letter-spacing: 1px;")
            self.txt_reason = QPlainTextEdit()
            self.txt_reason.setReadOnly(True)
            lo = QLabel("ASSISTANT OUTPUT")
            lo.setStyleSheet("color: #76b900; font-size: 10px; font-weight: 700; letter-spacing: 1px;")
            self.txt_out = QPlainTextEdit()
            self.txt_out.setReadOnly(True)
            t3_lay.addWidget(lr)
            t3_lay.addWidget(self.txt_reason, stretch=1)
            t3_lay.addWidget(lo)
            t3_lay.addWidget(self.txt_out, stretch=1)
            self.tabs.addTab(t3, "Reasoning && Output")

            # Tab 4: Raw Trace JSON
            t4 = QWidget()
            t4_lay = QVBoxLayout(t4)
            t4_lay.setContentsMargins(10, 10, 10, 10)
            self.txt_raw = QPlainTextEdit()
            self.txt_raw.setReadOnly(True)
            t4_lay.addWidget(self.txt_raw)
            self.tabs.addTab(t4, "Raw Trace JSON")

            lay.addWidget(self.tabs, stretch=1)

            # Footer buttons
            btns = QHBoxLayout()
            btn_refresh = QPushButton("Refresh Live")
            btn_refresh.clicked.connect(self._on_refresh)
            btn_copy = QPushButton("Copy Trace JSON")
            btn_copy.clicked.connect(self._copy_json)
            btn_close = QPushButton("Close")
            btn_close.clicked.connect(self.accept)
            self.lbl_copy_ok = QLabel("")
            self.lbl_copy_ok.setStyleSheet("color: #76b900; font-size: 11px; font-weight: 600;")
            btns.addWidget(btn_refresh)
            btns.addWidget(btn_copy)
            btns.addWidget(self.lbl_copy_ok)
            btns.addStretch(1)
            btns.addWidget(btn_close)
            lay.addLayout(btns)

            self._render_all()

        def _fetch_full_trace(self):
            rid = self._rec.get("req_id")
            if not rid:
                return
            try:
                key = _read_key()
                hdrs = {"Authorization": f"Bearer {key}"} if key else {}
                req = urllib.request.Request(f"http://127.0.0.1:4000/spark/trace/{rid}", headers=hdrs)
                with urllib.request.urlopen(req, timeout=1.5) as r:
                    full = json.loads(r.read().decode("utf-8")).get("trace")
                    if isinstance(full, dict):
                        self._rec = full
            except Exception:
                pass

        def _on_refresh(self):
            self._fetch_full_trace()
            self._render_all()
            self.lbl_copy_ok.setText("Refreshed from gateway RAM.")

        def _render_all(self):
            redact = self.chk_redact.isChecked()
            rec = self._rec

            fin = str(rec.get("finish") or "stop")
            fin_bg, fin_fg = (
                ("#0f2c3a", "#38bdf8") if fin == "streaming"
                else ("#2e1846", "#c084fc") if "tool" in fin
                else ("#14331a", "#76b900") if fin in ("stop", "done", "active")
                else ("#3a250d", "#fbbf24")
            )
            self.lbl_fin.setText(f" {fin} ")
            self.lbl_fin.setStyleSheet(f"background: {fin_bg}; color: {fin_fg}; border-radius: 5px; padding: 3px 8px; font-weight: 700; font-size: 11px;")

            pr = int(rec.get("prompt") or 0)
            ca = int(rec.get("cached") or 0)
            hit = float(rec.get("hit_pct") or (ca / pr * 100.0 if pr > 0 else 0.0))
            gen = int(rec.get("gen") or 0)
            ttft_ms = float(rec.get("ttft_ms") or 0.0)
            ttft_s = f"{ttft_ms / 1000:.2f}s" if ttft_ms >= 1000 else f"{ttft_ms:.0f}ms"
            roles = rec.get("roles") or {}
            role_str = " · ".join(f"{k}:{v}" for k, v in roles.items()) if roles else f"slot {rec.get('slot', 0)}"
            params = rec.get("params") or {}
            param_str = " · ".join(f"{k}={v}" for k, v in params.items()) if params else "engine defaults"

            self._tile_bodies["tokens"].setText(
                f"In:  {pr:,} ({ca:,} cached · {hit:.0f}%)\nOut: {gen:,} tok · {rec.get('reasoning_chars', 0):,}r / {rec.get('output_chars', 0):,}c"
            )
            self._tile_bodies["timing"].setText(
                f"Decode: {float(rec.get('tps') or 0):.2f} t/s · TTFT: {ttft_s}\nPrefill: {float(rec.get('prefill_tps') or 0):.0f} t/s · E2E: {float(rec.get('total_s') or 0):.2f}s"
            )
            self._tile_bodies["tools"].setText(
                f"Turns: {rec.get('turns', 0)} ({role_str})\nAttached: {rec.get('tools', 0)} · Invoked: {len(rec.get('tool_calls') or [])}"
            )
            self._tile_bodies["params"].setText(param_str)

            tcalls = rec.get("tool_calls") or []
            avail = rec.get("available_tools") or []
            self.lbl_tc_hdr.setText(f"TOOL CALLS INVOKED ({len(tcalls)})  ·  AVAILABLE SCHEMAS ({len(avail)})")

            if not rec.get("req_id"):
                self.txt_prompt.setPlainText(
                    "Engine interval/journal log entry (bypassed spark-gateway :4000).\n"
                    "Route clients through http://127.0.0.1:4000/v1 (and restart spark-gateway once idle) "
                    "to inspect full prompts, conversation turns, reasoning, and tool calls."
                )
            elif redact:
                self.txt_prompt.setPlainText(f"[REDACTED — {pr:,} prompt tokens across {rec.get('turns', 0)} messages]")
            else:
                self.txt_prompt.setPlainText(rec.get("prompt_full") or rec.get("prompt_preview") or "(no user text content)")

            # Tool calls panel
            lines = []
            if tcalls:
                for idx, tc in enumerate(tcalls, 1):
                    cid = f"  [{tc.get('id')}]" if tc.get("id") else ""
                    lines.append(f"#{idx}  {tc.get('name', 'unknown')}{cid}")
                    if redact:
                        lines.append("    arguments: [REDACTED]")
                    else:
                        raw_args = tc.get("arguments") or "{}"
                        try:
                            pretty = json.dumps(json.loads(raw_args), indent=2)
                            for pl in pretty.splitlines():
                                lines.append("    " + pl)
                        except Exception:
                            lines.append("    " + str(raw_args))
                    lines.append("")
            else:
                lines.append("No tool calls were invoked in this turn.")
            if avail:
                lines.append("─" * 72)
                lines.append(f"Attached tool schemas ({len(avail)}): " + ", ".join(avail))
            self.txt_tools.setPlainText("\n".join(lines).rstrip())

            # Full conversation turns tab
            mtrace = rec.get("messages_trace") or []
            if redact:
                self.txt_turns.setPlainText(f"[REDACTED — {len(mtrace)} captured messages]")
            elif mtrace:
                tlines = []
                for idx, msg in enumerate(mtrace, 1):
                    role = str(msg.get("role", "unknown")).upper()
                    extra = f" ({msg['name']})" if msg.get("name") else (f" [call_id={msg['tool_call_id']}]" if msg.get("tool_call_id") else "")
                    tlines.append(f"=== [{idx}/{len(mtrace)}] {role}{extra} ===")
                    if msg.get("content"):
                        tlines.append(str(msg["content"]))
                    for mtc in msg.get("tool_calls") or []:
                        tlines.append(f"  -> TOOL CALL: {mtc.get('name')}({mtc.get('arguments')})")
                    tlines.append("")
                self.txt_turns.setPlainText("\n".join(tlines).rstrip())
            else:
                self.txt_turns.setPlainText(rec.get("prompt_full") or rec.get("prompt_preview") or "(no turn history captured)")

            # Reasoning & Output tab
            if redact:
                self.txt_reason.setPlainText(f"[REDACTED — {rec.get('reasoning_chars', 0):,} reasoning chars]")
                self.txt_out.setPlainText(f"[REDACTED — {rec.get('output_chars', 0):,} output chars]")
            else:
                self.txt_reason.setPlainText(rec.get("reasoning_text") or "(no separate reasoning trace emitted)")
                self.txt_out.setPlainText(rec.get("output_text") or rec.get("output_preview") or "(tool-only turn or still streaming)")

            # Raw JSON tab
            if redact:
                safe = {k: v for k, v in rec.items() if k not in ("prompt_preview", "prompt_full", "messages_trace", "reasoning_text", "output_text", "output_preview")}
                self.txt_raw.setPlainText(json.dumps(safe, indent=2))
            else:
                self.txt_raw.setPlainText(json.dumps(rec, indent=2))

        def _copy_json(self):
            QApplication.clipboard().setText(self.txt_raw.toPlainText())
            self.lbl_copy_ok.setText("Copied trace JSON to clipboard!")

    class MainWindow(QMainWindow):
        def __init__(self, col: TelemetryCollector, sec: float):
            super().__init__()
            self.setWindowTitle(f"DGX Spark Cluster Telemetry — {col.hostname}")
            self._hostname = col.hostname
            self.resize(1380, 880)
            self._gw_models_populated = False
            self._action_worker: GatewayActionWorker | None = None
            icon_path = Path.home() / ".local/share/icons/hicolor/scalable/apps/spark-telemetry.svg"
            if not icon_path.is_file():
                icon_path = Path(__file__).resolve().parent / "assets/spark-telemetry.svg"
            if icon_path.is_file():
                self.setWindowIcon(QIcon(str(icon_path)))

            self.setStyleSheet("""
                QMainWindow, QWidget { background: #0a0e14; color: #e2e8f0; font-family: 'Ubuntu', 'Sans Serif'; }
                QFrame#GraphCard, QFrame#PanelCard {
                    background: #111822; border: 1px solid #1e293b; border-radius: 10px;
                }
                QPushButton, QComboBox {
                    background: #172030; color: #e2e8f0; border: 1px solid #2b3b52;
                    border-radius: 6px; padding: 4px 10px; font-weight: 600; font-size: 11px;
                }
                QPushButton:hover, QComboBox:hover { border-color: #76b900; }
                QPushButton#BtnUnload:hover { border-color: #f87171; color: #fca5a5; }
                QPushButton#BtnPdf { border-color: #1e4b6e; color: #38bdf8; }
                QPushButton#BtnPdf:hover { border-color: #38bdf8; background: #12283d; color: #e0f2fe; }
                QPushButton#BtnLearn { border-color: #2b3b52; color: #cbd5e1; }
                QPushButton#BtnLearn:hover { border-color: #38bdf8; color: #e0f2fe; }
                QPushButton#BtnLearn:checked {
                    background: #102a43; color: #38bdf8; border: 1.5px solid #38bdf8;
                }
                QTableWidget {
                    background: #0d131c; alternate-background-color: #121a26;
                    border: none; gridline-color: #1e293b; font-family: monospace; font-size: 11px;
                }
                QHeaderView::section {
                    background: #162030; color: #94a3b8; border: none;
                    border-bottom: 1px solid #263448; padding: 5px 6px; font-size: 11px; font-weight: 700;
                }
            """)

            central = QWidget()
            self.setCentralWidget(central)
            root = QVBoxLayout(central)
            root.setContentsMargins(14, 10, 14, 10)
            root.setSpacing(9)

            # Top header bar + Model Switcher Control Deck
            hdr = QHBoxLayout()
            hdr.setSpacing(8)
            title_lbl = QLabel("⚡ DGX SPARK")
            title_lbl.setStyleSheet("color: #76b900; font-size: 16px; font-weight: 800; letter-spacing: 1px;")
            self.lbl_host = QLabel(f" {col.hostname} ")
            self.lbl_host.setStyleSheet("background: #172334; color: #38bdf8; border-radius: 6px; padding: 4px 8px; font-weight: 700; font-size: 11px;")
            self.lbl_status = QLabel("● CONNECTING")
            self.lbl_status.setStyleSheet("background: #1e293b; color: #fbbf24; border-radius: 6px; padding: 4px 9px; font-weight: 700; font-size: 11px;")
            self.lbl_model = QLabel("—")
            self.lbl_model.setStyleSheet("color: #cbd5e1; font-size: 11px; font-weight: 600;")

            self.cmb_model = QComboBox()
            self.cmb_model.setMinimumWidth(168)
            self.btn_switch = QPushButton("Switch")
            self.btn_switch.clicked.connect(self._on_switch_model)
            self.btn_unload = QPushButton("Unload")
            self.btn_unload.setObjectName("BtnUnload")
            self.btn_unload.clicked.connect(self._on_unload_model)
            self.lbl_idle = QLabel("Idle: off")
            self.lbl_idle.setStyleSheet("background: #141c28; color: #94a3b8; border: 1px solid #1e293b; border-radius: 6px; padding: 4px 8px; font-size: 10px; font-weight: 700;")

            self.lbl_uptime = QLabel("")
            self.lbl_uptime.setStyleSheet("color: #64748b; font-size: 11px;")

            self.cmb_window = QComboBox()
            self.cmb_window.addItems(["1m", "5m", "15m"])
            self.cmb_window.setCurrentText("1m")
            self.cmb_window.currentTextChanged.connect(self._on_window_change)

            self.cmb_rate = QComboBox()
            self.cmb_rate.addItems(["1.0s", "2.0s", "5.0s"])
            self.cmb_rate.setCurrentText(f"{sec:.1f}s" if f"{sec:.1f}s" in ("1.0s", "2.0s", "5.0s") else "1.0s")
            self.cmb_rate.currentTextChanged.connect(self._on_rate_change)

            self.btn_pause = QPushButton("Pause")
            self.btn_pause.clicked.connect(self._toggle_pause)

            self.btn_learn = QPushButton("? Learn")
            self.btn_learn.setObjectName("BtnLearn")
            self.btn_learn.setCheckable(True)
            self.btn_learn.setToolTip("Highlight all ⓘ info icons — click any ⓘ to see plain-English explanations with live numbers")
            self.btn_learn.toggled.connect(self._toggle_learn_mode)

            self.btn_pdf = QPushButton("PDF")
            self.btn_pdf.setObjectName("BtnPdf")
            self.btn_pdf.setToolTip("Capture dashboard layout + expanded inference & tool-call rows as a multi-page PDF")
            self.btn_pdf.clicked.connect(self._on_export_pdf)
            self._last_snap: dict = {}
            self._info_badges: list[InfoBadge] = []
            self._guide_popover: MetricGuidePopover | None = None
            self._learn_tick = 0
            self._learn_timer = QTimer(self)
            self._learn_timer.setInterval(90)
            self._learn_timer.timeout.connect(self._pulse_learn_badges)

            def _mk_info(key: str, accent: str, tip: str) -> InfoBadge:
                b = InfoBadge(key, accent, tip, self._show_metric_guide)
                self._info_badges.append(b)
                return b

            hdr.addWidget(title_lbl)
            hdr.addWidget(self.lbl_host)
            hdr.addWidget(self.lbl_status)
            hdr.addWidget(self.lbl_model)
            hdr.addStretch(1)
            hdr.addWidget(self.cmb_model)
            hdr.addWidget(self.btn_switch)
            hdr.addWidget(self.btn_unload)
            hdr.addWidget(self.lbl_idle)
            hdr.addWidget(self.lbl_uptime)
            hdr.addWidget(self.cmb_window)
            hdr.addWidget(self.cmb_rate)
            hdr.addWidget(self.btn_pause)
            hdr.addWidget(self.btn_learn)
            hdr.addWidget(self.btn_pdf)
            root.addLayout(hdr)

            # Row 1: 6 KPI Cards
            kpi_row = QHBoxLayout()
            kpi_row.setSpacing(10)
            self.card_tps = KpiCard(
                "Decode Speed", "#76b900",
                info_badge=_mk_info("kpi_decode", "#76b900", "How fast the AI is writing tokens right now"),
            )
            self.mtp_waterfall = MtpWaterfallWidget()
            self.card_spec = KpiCard(
                "Speculation", "#00d4ff", extra_widget=self.mtp_waterfall,
                info_badge=_mk_info("kpi_spec", "#00d4ff", "Multi-token guess-ahead speedup & accuracy"),
            )
            self.card_slots = KpiCard(
                "Slots & KV Cache", "#a855f7", show_bar=True,
                info_badge=_mk_info("kpi_slots", "#a855f7", "Active requests & short-term conversation memory"),
            )
            self.card_cache = KpiCard(
                "Prompt & Cache", "#22c55e", show_bar=True,
                info_badge=_mk_info("kpi_cache", "#22c55e", "How much prompt re-reading is skipped via cache"),
            )
            self.card_gpu = KpiCard(
                "Cluster GPUs & Power", "#f59e0b", show_bar=True,
                info_badge=_mk_info("kpi_gpu", "#f59e0b", "Combined GPU wattage, clocks, temps & throttle guard"),
            )
            self.card_mem = KpiCard(
                "Cluster Memory", "#38bdf8", show_bar=True,
                info_badge=_mk_info("kpi_mem", "#38bdf8", "Combined unified RAM across Spark 1 & Spark 2"),
            )
            for c in (self.card_tps, self.card_spec, self.card_slots, self.card_cache, self.card_gpu, self.card_mem):
                kpi_row.addWidget(c)
            root.addLayout(kpi_row)

            # Row 2: 2x2 Real-Time Graphs
            grid = QGridLayout()
            grid.setSpacing(10)
            self.g_tps = SmoothGraphWidget(
                "Inference Throughput (tok/s)", " t/s", [("Live", "#76b900"), ("Avg", "#00d4ff")],
                info_badge=_mk_info("graph_tps", "#76b900", "Live vs. average token generation speed over time"),
            )
            self.g_gpu = SmoothGraphWidget(
                "Dual-Node GB10 GPU & Thermals", "",
                [("S1%", "#22c55e"), ("S2%", "#00d4ff"), ("S1°C", "#f59e0b"), ("S2°C", "#fb7185")],
                fixed_max=100.0, show_peak=False,
                info_badge=_mk_info("graph_gpu", "#22c55e", "Dual-node GPU load balance & temperatures"),
            )
            self.g_rdma = SmoothGraphWidget(
                "Dual-Rail RoCE Bandwidth (MB/s)", " MB/s", [("Rail 0", "#00d4ff"), ("Rail 1", "#a855f7")],
                info_badge=_mk_info("graph_rdma", "#00d4ff", "200G DAC cable traffic syncing both Sparks"),
            )
            self.g_mem = SmoothGraphWidget(
                "Cluster Memory (GiB) & KV Context", "", [("RAM GiB", "#38bdf8"), ("KV K-tok", "#f59e0b")], show_peak=False,
                info_badge=_mk_info("graph_mem", "#38bdf8", "Total cluster RAM stability & KV context size"),
            )
            grid.addWidget(self.g_tps, 0, 0)
            grid.addWidget(self.g_gpu, 0, 1)
            grid.addWidget(self.g_rdma, 1, 0)
            grid.addWidget(self.g_mem, 1, 1)
            root.addLayout(grid, stretch=3)

            # Row 3: Split Bottom Panel (Services/RDMA/Nodes + Recent Requests)
            bot = QHBoxLayout()
            bot.setSpacing(10)

            left_card = QFrame()
            left_card.setObjectName("PanelCard")
            l_lay = QVBoxLayout(left_card)
            l_lay.setContentsMargins(14, 10, 12, 10)
            l_lay.setSpacing(5)
            l_hdr_row = QHBoxLayout()
            l_hdr_row.setContentsMargins(0, 0, 0, 0)
            l_hdr = QLabel("DUAL-RAIL ROCE, NODE HEALTH & CLUSTER SERVICES")
            l_hdr.setStyleSheet("background: transparent; color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1px;")
            l_hdr_row.addWidget(l_hdr)
            l_hdr_row.addStretch(1)
            l_hdr_row.addWidget(_mk_info("panel_health", "#38bdf8", "DAC cable errors, per-node vitals, services & NVMe"))
            self.lbl_rdma = QLabel("RDMA: —")
            self.lbl_rdma.setStyleSheet("background: transparent; font-family: monospace; font-size: 11px; color: #e2e8f0;")
            self.lbl_nodes_mem = QLabel("Nodes: —")
            self.lbl_nodes_mem.setStyleSheet("background: transparent; font-family: monospace; font-size: 11px; color: #38bdf8;")
            self.lbl_services = QLabel("Services: —")
            self.lbl_services.setWordWrap(True)
            self.lbl_services.setStyleSheet("background: transparent; font-size: 11px; color: #cbd5e1;")
            self.lbl_queue = QLabel("Queue: —")
            self.lbl_queue.setWordWrap(True)
            self.lbl_queue.setStyleSheet("background: transparent; font-size: 10px; color: #38bdf8;")
            self.lbl_disk = QLabel("NVMe: —")
            self.lbl_disk.setStyleSheet("background: transparent; font-size: 10px; color: #94a3b8;")
            l_lay.addLayout(l_hdr_row)
            l_lay.addWidget(self.lbl_rdma)
            l_lay.addWidget(self.lbl_nodes_mem)
            l_lay.addWidget(self.lbl_services)
            l_lay.addWidget(self.lbl_queue)
            l_lay.addWidget(self.lbl_disk)
            l_lay.addStretch(1)

            right_card = QFrame()
            right_card.setObjectName("PanelCard")
            r_lay = QVBoxLayout(right_card)
            r_lay.setContentsMargins(14, 10, 12, 10)
            r_lay.setSpacing(5)
            r_hdr_row = QHBoxLayout()
            r_hdr_row.setContentsMargins(0, 0, 0, 0)
            r_hdr = QLabel("PROMPT ANALYTICS & RECENT INFERENCE ACTIVITY  ·  (click any row to inspect prompt & tool calls)")
            r_hdr.setStyleSheet("background: transparent; color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1px;")
            r_hdr_row.addWidget(r_hdr)
            r_hdr_row.addStretch(1)
            r_hdr_row.addWidget(_mk_info("panel_activity", "#c084fc", "Live AI activity banner, prompt stats & clickable traces"))
            self.lbl_prompt_bar = QLabel("Prompts: —")
            self.lbl_prompt_bar.setWordWrap(True)
            self.lbl_prompt_bar.setStyleSheet(
                "background: #0d1520; color: #cbd5e1; border: 1px solid #1e293b; "
                "border-radius: 6px; padding: 5px 9px; font-family: monospace; font-size: 10px;"
            )
            self.live_now_frame = QFrame()
            self.live_now_frame.setCursor(Qt.PointingHandCursor)
            self.live_now_frame.setStyleSheet(
                "QFrame { background: #0c1724; border: 1px solid #1e3a5f; border-left: 3px solid #38bdf8; border-radius: 6px; }"
            )
            ln_lay = QHBoxLayout(self.live_now_frame)
            ln_lay.setContentsMargins(9, 5, 9, 5)
            ln_lay.setSpacing(8)
            self.lbl_live_badge = QLabel("○ IDLE")
            self.lbl_live_badge.setStyleSheet("background: transparent; color: #64748b; font-weight: 800; font-size: 10px; border: none;")
            self.lbl_live_text = QLabel("Waiting for next prompt…")
            self.lbl_live_text.setStyleSheet("background: transparent; color: #94a3b8; font-family: monospace; font-size: 10px; border: none;")
            ln_lay.addWidget(self.lbl_live_badge)
            ln_lay.addWidget(self.lbl_live_text, stretch=1)
            self.live_now_frame.mousePressEvent = self._on_live_banner_clicked
            self._live_active_rec: dict | None = None

            self.tbl = QTableWidget(0, 8)
            self.tbl.setHorizontalHeaderLabels(["Time", "Slot", "Prompt / Tools", "Gen", "TTFT / Pre", "tok/s", "mean_a", "State"])
            self.tbl.setAlternatingRowColors(True)
            self.tbl.setSelectionBehavior(QTableWidget.SelectRows)
            self.tbl.setSelectionMode(QTableWidget.SingleSelection)
            self.tbl.setCursor(Qt.PointingHandCursor)
            self.tbl.verticalHeader().setVisible(False)
            self.tbl.verticalHeader().setDefaultSectionSize(22)
            self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
            self.tbl.cellClicked.connect(self._on_row_clicked)
            self._recent_rows: list[dict] = []
            hdr_view = self.tbl.horizontalHeader()
            for ci in range(8):
                hdr_view.setSectionResizeMode(ci, QHeaderView.Stretch if ci == 2 else QHeaderView.ResizeToContents)
            r_lay.addLayout(r_hdr_row)
            r_lay.addWidget(self.lbl_prompt_bar)
            r_lay.addWidget(self.live_now_frame)
            r_lay.addWidget(self.tbl)

            bot.addWidget(left_card, stretch=4)
            bot.addWidget(right_card, stretch=6)
            root.addLayout(bot, stretch=2)

            self.worker = PollWorker(col, sec)
            self.worker.updated.connect(self._on_update)
            self.worker.start()

        def _on_window_change(self, txt: str):
            pts = {"1m": 60, "5m": 300, "15m": 900}.get(txt, 60)
            for g in (self.g_tps, self.g_gpu, self.g_rdma, self.g_mem):
                g.set_window(pts)

        def _on_rate_change(self, txt: str):
            try:
                self.worker.interval = float(txt.rstrip("s"))
            except ValueError:
                pass

        def _toggle_pause(self):
            self.worker.paused = not self.worker.paused
            self.btn_pause.setText("Resume" if self.worker.paused else "Pause")

        def _toggle_learn_mode(self, checked: bool):
            self.btn_learn.setText("? Learn ●" if checked else "? Learn")
            if checked:
                self._learn_tick = 0
                self._pulse_learn_badges()
                self._learn_timer.start()
            else:
                self._learn_timer.stop()
                for b in self._info_badges:
                    b.set_learn_glow(False, 0.0)

        def _pulse_learn_badges(self):
            self._learn_tick += 1
            # Smooth gentle breathing wave between 0.50 and 1.00
            phase = 0.75 + 0.25 * math.sin(self._learn_tick * 0.22)
            for b in self._info_badges:
                b.set_learn_glow(True, phase)

        def _show_metric_guide(self, key: str, anchor: QWidget):
            if self._guide_popover is not None:
                try:
                    self._guide_popover.close()
                except Exception:
                    pass
            guide = build_metric_guide(key, self._last_snap or {})
            self._guide_popover = MetricGuidePopover(guide, parent=self)
            self._guide_popover.show_anchored(anchor)

        def _freeze_rows_with_traces(self) -> list[dict]:
            rows_src = [dict(r) for r in self._recent_rows]
            if self._live_active_rec:
                lrid = self._live_active_rec.get("req_id")
                if lrid and not any(r.get("req_id") == lrid for r in rows_src):
                    rows_src.insert(0, dict(self._live_active_rec))
            key = _read_key()
            hdrs = {"Authorization": f"Bearer {key}"} if key else {}
            enriched: list[dict] = []
            for r in rows_src:
                rid = r.get("req_id")
                if rid and not r.get("prompt_full"):
                    try:
                        req = urllib.request.Request(f"http://127.0.0.1:4000/spark/trace/{rid}", headers=hdrs)
                        with urllib.request.urlopen(req, timeout=0.5) as resp:
                            full = json.loads(resp.read().decode("utf-8")).get("trace")
                            if isinstance(full, dict):
                                prev_tot = float(r.get("total_s") or 0.0)
                                merged = {**r, **full}
                                if float(merged.get("total_s") or 0.0) <= 0.0 and prev_tot > 0.0:
                                    merged["total_s"] = prev_tot
                                r = merged
                    except Exception:
                        pass
                enriched.append(r)
            return enriched

        def _capture_to_pdf(
            self,
            out_path: str,
            frozen_pix: QPixmap | None = None,
            captured_at: str | None = None,
            frozen_rows: list[dict] | None = None,
        ) -> None:
            pix = frozen_pix if frozen_pix is not None else self.grab()
            rows = frozen_rows if frozen_rows is not None else self._freeze_rows_with_traces()
            ts = captured_at or datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
            wg = (self._last_snap.get("warpgrid") or {})
            model = wg.get("model") or "unknown"
            engine = wg.get("engine") or "unknown"
            footer = f"DGX Spark Telemetry  ·  Captured {ts}  ·  {self._hostname}  ·  {model} ({engine})"
            header_meta = f"{model} ({engine})  ·  {ts}"
            export_report_to_pdf(pix, out_path, footer, rows=rows, header_meta=header_meta)

        def _on_export_pdf(self):
            # Freeze exact full-layout frame AND full expanded inference traces at the millisecond of button depression
            frozen_pix = self.grab()
            frozen_rows = self._freeze_rows_with_traces()
            now_dt = datetime.now().astimezone()
            captured_at = now_dt.strftime("%Y-%m-%d %H:%M:%S %Z")
            wg = (self._last_snap.get("warpgrid") or {})
            model_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(wg.get("model") or "cluster")).strip("-")
            default_dir = Path.home() / "Downloads"
            default_dir.mkdir(parents=True, exist_ok=True)
            default_file = str(default_dir / f"spark-telemetry-{model_slug}-{now_dt.strftime('%Y%m%d-%H%M%S')}.pdf")

            out_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Telemetry Snapshot as PDF",
                default_file,
                "PDF Documents (*.pdf)",
            )
            if not out_path:
                return
            if not out_path.lower().endswith(".pdf"):
                out_path += ".pdf"
            try:
                self._capture_to_pdf(out_path, frozen_pix=frozen_pix, captured_at=captured_at, frozen_rows=frozen_rows)
                self.btn_pdf.setText("Saved!")
                self.btn_pdf.setStyleSheet("background: #14331a; color: #76b900; border: 1px solid #22c55e; border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11px;")
                QTimer.singleShot(3000, self._reset_pdf_btn)
            except Exception as exc:
                self.btn_pdf.setText("PDF Err")
                self.btn_pdf.setToolTip(str(exc))
                QTimer.singleShot(4000, self._reset_pdf_btn)

        def _reset_pdf_btn(self):
            self.btn_pdf.setText("PDF")
            self.btn_pdf.setStyleSheet("")
            self.btn_pdf.setToolTip("Capture dashboard layout + expanded inference & tool-call rows as a multi-page PDF")

        def _on_row_clicked(self, row: int, _col: int):
            if 0 <= row < len(self._recent_rows):
                dlg = RequestInspectorDialog(self._recent_rows[row], parent=self)
                dlg.exec_()

        def _on_live_banner_clicked(self, _event):
            if self._live_active_rec:
                dlg = RequestInspectorDialog(self._live_active_rec, parent=self)
                dlg.exec_()

        def _on_switch_model(self):
            model = self.cmb_model.currentText().strip()
            if not model:
                return
            self.btn_switch.setEnabled(False)
            self.btn_unload.setEnabled(False)
            self.lbl_status.setText("● SWITCHING")
            self.lbl_status.setStyleSheet("background: #33270d; color: #fbbf24; border-radius: 6px; padding: 4px 9px; font-weight: 700; font-size: 11px;")
            self._action_worker = GatewayActionWorker("switch", model)
            self._action_worker.finished_msg.connect(self._on_action_done)
            self._action_worker.start()

        def _on_unload_model(self):
            self.btn_switch.setEnabled(False)
            self.btn_unload.setEnabled(False)
            self.lbl_status.setText("● UNLOADING")
            self.lbl_status.setStyleSheet("background: #33270d; color: #fbbf24; border-radius: 6px; padding: 4px 9px; font-weight: 700; font-size: 11px;")
            self._action_worker = GatewayActionWorker("unload")
            self._action_worker.finished_msg.connect(self._on_action_done)
            self._action_worker.start()

        def _on_action_done(self, ok: bool, msg: str):
            self.btn_switch.setEnabled(True)
            self.btn_unload.setEnabled(True)
            if not ok:
                self.lbl_idle.setText(msg[:28])
                self.lbl_idle.setStyleSheet("background: #3a1414; color: #fca5a5; border: 1px solid #7f1d1d; border-radius: 6px; padding: 4px 8px; font-size: 10px; font-weight: 700;")

        def _on_update(self, s: dict):
            self._last_snap = s
            wg = s["warpgrid"]
            gpu = s["gpu"]
            cg = s.get("cluster_gpu") or {}
            mem = s["memory"]
            rdma = s["rdma"]
            gw = s.get("gateway") or {}

            # Gateway status & model selector sync
            gw_models = [m["id"] for m in (gw.get("models") or []) if m.get("id")]
            if gw_models and not self._gw_models_populated:
                self.cmb_model.clear()
                self.cmb_model.addItems(gw_models)
                if gw.get("active_model") in gw_models:
                    self.cmb_model.setCurrentText(gw["active_model"])
                self._gw_models_populated = True

            gw_state = gw.get("state") or ""
            if gw_state == "loading":
                self.lbl_status.setText(f"● LOADING {gw.get('target_model') or ''}".strip())
                self.lbl_status.setStyleSheet("background: #33270d; color: #fbbf24; border-radius: 6px; padding: 4px 9px; font-weight: 700; font-size: 11px;")
            elif wg["online"]:
                self.lbl_status.setText("● ONLINE")
                self.lbl_status.setStyleSheet("background: #14331a; color: #76b900; border-radius: 6px; padding: 4px 9px; font-weight: 700; font-size: 11px;")
            else:
                self.lbl_status.setText("● UNLOADED" if gw_state == "unloaded" else "● OFFLINE")
                self.lbl_status.setStyleSheet("background: #3a1414; color: #f87171; border-radius: 6px; padding: 4px 9px; font-weight: 700; font-size: 11px;")

            idle_s = float(gw.get("idle_timeout_s") or 0)
            if idle_s > 0:
                rem = gw.get("idle_remaining_s")
                idle_txt = f"Idle: {int(rem // 60)}m{int(rem % 60):02d}s" if rem is not None else f"Idle: {int(idle_s // 60)}m"
                self.lbl_idle.setStyleSheet("background: #14262e; color: #38bdf8; border: 1px solid #1e3a5f; border-radius: 6px; padding: 4px 8px; font-size: 10px; font-weight: 700;")
            else:
                idle_txt = "Idle: off"
                self.lbl_idle.setStyleSheet("background: #141c28; color: #94a3b8; border: 1px solid #1e293b; border-radius: 6px; padding: 4px 8px; font-size: 10px; font-weight: 700;")
            self.lbl_idle.setText(idle_txt)

            rt = wg.get("runtime") or {}
            rt_parts = [wg["model"], rt.get("weight_format", ""), rt.get("kv_format", "")]
            self.lbl_model.setText(" · ".join(x for x in rt_parts if x))
            self.lbl_uptime.setText(f"Up {fmt_uptime(wg['uptime_s'])} · {s['timestamp']}")

            # KPI Cards
            hero_tps = wg["live_tps"] if wg["live_tps"] > 0.5 else wg["decode_tps"]
            pf = wg.get("prefill_tps", 0.0)
            pf_part = f" · Pre {fmt_k(int(pf))}/s" if pf > 1 else ""
            itl_part = f" · {wg.get('itl_ms', 0):.0f}ms/t" if wg.get("itl_ms", 0) > 0 else ""
            self.card_tps.set_data(f"{hero_tps:.1f} t/s", f"Avg {wg['decode_tps']:.1f}{itl_part}{pf_part}")

            eng_spec_title = {
                "vllm": "MTP SPECULATION",
                "warpgrid": "DSPARK SPECULATION",
                "sglang": "EAGLE / SPECULATION",
            }.get(wg.get("engine", ""), "SPECULATION")
            self.card_spec.lbl_title.setText(eng_spec_title)
            self.card_spec.set_data(
                f"{wg['spec_mean_a']:.2f} /step",
                f"Accept {wg['spec_accept_pct']:.1f}% · {fmt_k(wg['gen_tokens_total'])} out",
            )
            pos_rates = wg.get("spec_pos_rates") or []
            self.mtp_waterfall.setVisible(bool(pos_rates))
            if pos_rates:
                self.mtp_waterfall.set_rates(pos_rates)

            preempts = wg.get("preemptions", 0)
            pre_txt = f" · {preempts} pre" if wg.get("engine") == "vllm" else ""
            self.card_slots.set_alert("#f59e0b" if preempts > 0 else None)
            self.card_slots.set_data(
                f"{wg['active_slots']}/{wg['max_slots']} slots",
                f"KV {fmt_k(wg['kv_tokens'])}/{fmt_k(wg['kv_cap'])} ({wg['kv_pct']:.1f}%) · {wg['requests_total']}r{pre_txt}",
                pct=wg["kv_pct"],
            )
            ps = s.get("prompt_stats") or {}
            avg_p_txt = f"Avg {fmt_k(ps.get('avg_prompt_tok', 0))}" if ps.get("avg_prompt_tok", 0) > 0 else ""
            sub_p = f"{avg_p_txt} · {fmt_k(ps.get('prompt_computed_tok', 0))} new / {fmt_k(ps.get('prompt_cached_tok', 0))} hit".strip(" ·")
            self.card_cache.set_data(
                f"{wg['prefix_hit_pct']:.1f}% hit",
                sub_p,
                pct=wg["prefix_hit_pct"],
            )

            # Prompt Analytics Strip above activity table
            p_chips = [
                f"<span style='color:#38bdf8;'><b>Avg&nbsp;In:</b>&nbsp;{fmt_k(ps.get('avg_prompt_tok', 0))}</span>",
                f"<span style='color:#76b900;'><b>Avg&nbsp;Out:</b>&nbsp;{fmt_k(ps.get('avg_gen_tok', 0))}</span>",
                f"<span style='color:#22c55e;'><b>Computed:</b>&nbsp;{fmt_k(ps.get('prompt_computed_tok', 0))}</span>",
                f"<span style='color:#00d4ff;'><b>Cached:</b>&nbsp;{fmt_k(ps.get('prompt_cached_tok', 0))}"
                + (f"&nbsp;(~{ps['prefill_saved_s']:.1f}s&nbsp;saved)" if ps.get("prefill_saved_s", 0) > 0.1 else "")
                + "</span>",
            ]
            if ps.get("prefill_tps", 0) > 1 or ps.get("avg_prefill_s", 0) > 0:
                p_chips.append(
                    f"<span style='color:#f59e0b;'><b>Prefill:</b>&nbsp;{fmt_k(int(ps.get('prefill_tps', 0)))}/s&nbsp;({ps.get('avg_prefill_s', 0):.2f}s)</span>"
                )
            if ps.get("avg_e2e_s", 0) > 0:
                p_chips.append(f"<span style='color:#a855f7;'><b>E2E:</b>&nbsp;{ps['avg_e2e_s']:.1f}s</span>")
            p_chips.append(f"<span style='color:#94a3b8;'><b>In:Out</b>&nbsp;{ps.get('io_ratio', '—')}</span>")
            if ps.get("tool_calls", 0) > 0:
                p_chips.append(f"<span style='color:#fb7185;'><b>Tools:</b>&nbsp;{ps['tool_calls']}</span>")
            self.lbl_prompt_bar.setText(" &nbsp;·&nbsp; ".join(p_chips))

            s1g = cg.get("s1") or {}
            s2g = cg.get("s2") or {}
            throttled = bool(cg.get("s1_throttled") or cg.get("s2_throttled"))
            total_w = float(cg.get("total_power_w", 0.0))
            tpw = float(cg.get("tok_per_watt", 0.0))
            if s1g or s2g:
                self.card_gpu.set_alert("#ef4444" if throttled else None)
                s1_clk = f"{s1g.get('clock_mhz', 0):.0f}" if s1g.get("clock_mhz") else "?"
                s2_clk = f"{s2g.get('clock_mhz', 0):.0f}" if s2g.get("clock_mhz") else "?"
                avg_util = (s1g.get("util_pct", 0.0) + s2g.get("util_pct", s1g.get("util_pct", 0.0))) / 2.0
                if throttled:
                    self.card_gpu.set_data(
                        f"THROTTLE · {total_w:.0f}W",
                        f"S1 {s1_clk}MHz {s1g.get('temp_c', 0):.0f}° · S2 {s2_clk}MHz {s2g.get('temp_c', 0):.0f}°",
                        pct=avg_util,
                    )
                else:
                    self.card_gpu.set_data(
                        f"{total_w:.0f}W · {tpw:.2f} t/W",
                        f"S1 {s1_clk}MHz {s1g.get('temp_c', 0):.0f}° · S2 {s2_clk}MHz {s2g.get('temp_c', 0):.0f}°",
                        pct=avg_util,
                    )
            else:
                self.card_gpu.set_data("N/A", "nvidia-smi unavailable", pct=0)

            cm = s.get("cluster_memory") or {}
            comb = cm.get("combined") or mem
            s1m, s2m = cm.get("s1"), cm.get("s2")
            if s1m and s2m:
                self.card_mem.set_data(
                    f"{comb.get('used_gib', 0):.1f}/{comb.get('total_gib', 0):.0f} GiB",
                    f"Free {comb.get('avail_gib', 0):.1f}G (S1 {s1m['avail_gib']:.1f} · S2 {s2m['avail_gib']:.1f}) · Swp {comb.get('swap_used_gib', 0):.1f}G",
                    pct=comb.get("used_pct", 0),
                )
                s1_gstr = f"  GPU {s1g['util_pct']:.0f}% {s1g['temp_c']:.0f}°C {s1g['power_w']:.0f}W" if "util_pct" in s1g else ""
                s2_gstr = f"  GPU {s2g['util_pct']:.0f}% {s2g['temp_c']:.0f}°C {s2g['power_w']:.0f}W" if "util_pct" in s2g else ""
                self.lbl_nodes_mem.setText(
                    f"S1: {s1m['used_gib']:5.1f}/{s1m['total_gib']:.1f}G ({s1m['avail_gib']:4.1f}G free){s1_gstr}\n"
                    f"S2: {s2m['used_gib']:5.1f}/{s2m['total_gib']:.1f}G ({s2m['avail_gib']:4.1f}G free){s2_gstr}"
                )
            else:
                self.card_mem.set_data(
                    f"{mem.get('used_gib', 0):.1f}/{mem.get('total_gib', 0):.0f} GiB",
                    f"Free {mem.get('avail_gib', 0):.1f}G · Swap {mem.get('swap_used_gib', 0):.1f}G (1 node)",
                    pct=mem.get("used_pct", 0),
                )
                self.lbl_nodes_mem.setText(
                    f"Local ({s['host']}): {mem.get('used_gib', 0):.1f}/{mem.get('total_gib', 0):.1f} GiB"
                )

            # Graphs
            self.g_tps.push([wg["live_tps"], wg["decode_tps"]])
            self.g_gpu.push([
                float(s1g.get("util_pct", gpu.get("util_pct", 0.0))),
                float(s2g.get("util_pct", 0.0)),
                float(s1g.get("temp_c", gpu.get("temp_c", 0.0))),
                float(s2g.get("temp_c", 0.0)),
            ])
            r0 = (rdma[0]["rx_mbs"] + rdma[0]["tx_mbs"]) if len(rdma) > 0 else 0.0
            r1 = (rdma[1]["rx_mbs"] + rdma[1]["tx_mbs"]) if len(rdma) > 1 else 0.0
            self.g_rdma.push([r0, r1])
            self.g_mem.push([comb.get("used_gib", mem.get("used_gib", 0.0)), wg["kv_tokens"] / 1000.0])

            # Bottom left status
            rdma_lines = []
            for r in rdma:
                dot = "●" if r["active"] else "○"
                rdma_lines.append(
                    f"{dot} {r['dev']:<12}  RX {r['rx_mbs']:6.1f}  TX {r['tx_mbs']:6.1f} MB/s  err={r['errors']}"
                )
            self.lbl_rdma.setText("\n".join(rdma_lines) or "No RoCE RDMA links detected")

            svcs = []
            for k, v in s["services"].items():
                color = "#22c55e" if v == "active" else "#64748b"
                sym = "●" if v == "active" else "○"
                svcs.append(f"<span style='color:{color}; font-weight:700;'>{sym}&nbsp;{k}</span>")
            self.lbl_services.setText(" &nbsp;&nbsp; ".join(svcs))

            self.lbl_queue.setText(f"Queue: {s['queue_status'] or 'Idle / No local queue status'}")
            dk = s.get("disk") or {}
            self.lbl_disk.setText(
                f"NVMe Storage: {dk.get('free_tb', 0):.2f} TB free of {dk.get('total_tb', 0):.2f} TB ({dk.get('used_pct', 0):.0f}% used)  ·  Endpoint: {wg['endpoint']}"
            )

            # Update LIVE NOW activity banner (shows exact phase + rolling thought/tool/answer snippet)
            streaming_rec = next((r for r in s["recent"] if r.get("finish") == "streaming"), None)
            self._live_active_rec = streaming_rec
            if streaming_rec:
                ph = streaming_rec.get("live_phase") or "thinking"
                snip = streaming_rec.get("live_snippet") or streaming_rec.get("prompt_topic") or ""
                el = float(streaming_rec.get("total_s") or 0.0)
                gen_n = int(streaming_rec.get("gen") or 0)
                if ph == "prefilling":
                    accent, bg, badge = "#f59e0b", "#1e160a", f"● PREFILLING ({el:.1f}s)"
                    txt = f"Prompt: {streaming_rec.get('prompt_topic') or snip}"
                elif ph == "tool_call":
                    tname = streaming_rec.get("live_tool") or "tool"
                    accent, bg, badge = "#c084fc", "#1c1029", f"● CALLING {tname}"
                    txt = snip or "(streaming arguments…)"
                elif ph == "writing":
                    accent, bg, badge = "#76b900", "#0f1e12", f"● WRITING ({gen_n} tok · {el:.0f}s)"
                    txt = snip
                else:
                    accent, bg, badge = "#00d4ff", "#0c1b29", f"● THINKING ({gen_n} tok · {el:.0f}s)"
                    txt = snip
                if len(txt) > 120:
                    txt = txt[:117] + "…"
                self.live_now_frame.setStyleSheet(
                    f"QFrame {{ background: {bg}; border: 1px solid #1e293b; border-left: 3px solid {accent}; border-radius: 6px; }}"
                )
                self.lbl_live_badge.setText(badge)
                self.lbl_live_badge.setStyleSheet(f"background: transparent; color: {accent}; font-weight: 800; font-size: 10px; border: none;")
                self.lbl_live_text.setText(txt)
                self.lbl_live_text.setStyleSheet("background: transparent; color: #e2e8f0; font-family: monospace; font-size: 10px; border: none;")
            elif wg["active_slots"] > 0:
                self.live_now_frame.setStyleSheet(
                    "QFrame { background: #141c28; border: 1px solid #1e3a5f; border-left: 3px solid #f59e0b; border-radius: 6px; }"
                )
                self.lbl_live_badge.setText(f"● ACTIVE ({wg['active_slots']}/{wg['max_slots']} slots · {hero_tps:.1f} t/s)")
                self.lbl_live_badge.setStyleSheet("background: transparent; color: #f59e0b; font-weight: 800; font-size: 10px; border: none;")
                self.lbl_live_text.setText("Restart spark-gateway once idle to stream live prompt, thought & tool phases here")
                self.lbl_live_text.setStyleSheet("background: transparent; color: #94a3b8; font-family: monospace; font-size: 10px; border: none;")
            else:
                self.live_now_frame.setStyleSheet(
                    "QFrame { background: #0d131c; border: 1px solid #1e293b; border-left: 3px solid #334155; border-radius: 6px; }"
                )
                self.lbl_live_badge.setText("○ IDLE")
                self.lbl_live_badge.setStyleSheet("background: transparent; color: #64748b; font-weight: 800; font-size: 10px; border: none;")
                self.lbl_live_text.setText("Ready — active prompt, thought stream, and tool calls will appear here live")
                self.lbl_live_text.setStyleSheet("background: transparent; color: #64748b; font-family: monospace; font-size: 10px; border: none;")

            # Bottom right recent requests table
            recent = s["recent"][:10]
            self._recent_rows = list(recent)
            self.tbl.setRowCount(len(recent))
            for row, r in enumerate(recent):
                ttft_s = r.get("ttft_label") or (f"{r['ttft_ms']/1000:.2f}s" if r["ttft_ms"] >= 1000 else f"{r['ttft_ms']:.0f}ms")
                tcalls = r.get("tool_calls") or []
                if r.get("prompt_label"):
                    prompt_s = r["prompt_label"]
                else:
                    hit_s = f" ({r['hit_pct']:.0f}%)" if r.get("hit_pct") else (f" ({r['cached']:,})" if r.get("cached") else "")
                    if tcalls:
                        tnames = ", ".join(tc.get("name", "?") for tc in tcalls[:3])
                        if len(tcalls) > 3:
                            tnames += f" +{len(tcalls) - 3}"
                        prompt_s = f"{r['prompt']:,}{hit_s} · ⚡ {tnames}"
                    else:
                        ctx_s = f" [{r['turns']}m/{r['tools']}t]" if r.get("turns") else ""
                        prompt_s = f"{r['prompt']:,}{hit_s}{ctx_s}"
                vals = [
                    r["time"],
                    str(r["slot"]),
                    prompt_s,
                    f"{r['gen']:,}",
                    ttft_s,
                    f"{r['tps']:.2f}",
                    f"{r['mean_a']:.2f}",
                    r["finish"],
                ]
                for col_i, val in enumerate(vals):
                    item = QTableWidgetItem(val)
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter if col_i in (1, 3, 4, 5, 6) else (Qt.AlignLeft | Qt.AlignVCenter if col_i == 2 else Qt.AlignCenter))
                    if col_i == 2 and tcalls:
                        item.setForeground(QColor("#c084fc"))
                    elif col_i == 5 and r["tps"] >= 25.0:
                        item.setForeground(QColor("#76b900"))
                    elif col_i == 7:
                        if r["finish"] == "streaming":
                            item.setForeground(QColor("#38bdf8"))
                        elif "tool" in r["finish"]:
                            item.setForeground(QColor("#c084fc"))
                        elif r["finish"] in ("error", "cancelled", "length"):
                            item.setForeground(QColor("#f59e0b"))
                    self.tbl.setItem(row, col_i, item)

        def closeEvent(self, event):
            self.worker.stop()
            super().closeEvent(event)

    app = QApplication(sys.argv)
    win = MainWindow(collector, interval)
    win.show()
    sys.exit(app.exec_())


def main():
    p = argparse.ArgumentParser(description="DGX Spark Cluster Telemetry (CLI + PyQt5 GUI)")
    p.add_argument("--gui", action="store_true", help="Launch desktop GUI with live graphs")
    p.add_argument("--once", action="store_true", help="Print a single snapshot in terminal and exit")
    p.add_argument("--json", action="store_true", help="Output a single JSON telemetry snapshot and exit")
    p.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1.0)")
    p.add_argument("--url", type=str, default=None, help="Explicit WarpGrid/bridge URL (auto-detects 8000 then 4000)")
    args = p.parse_args()

    collector = TelemetryCollector(explicit_url=args.url)
    if args.json:
        collector.sample()
        time.sleep(0.3)
        print(json.dumps(collector.sample(), indent=2))
    elif args.gui:
        run_gui(collector, max(0.5, args.interval))
    else:
        run_cli(collector, once=args.once, interval=max(0.5, args.interval))


if __name__ == "__main__":
    main()
