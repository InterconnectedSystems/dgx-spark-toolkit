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
  spark-telemetry --pdf      # Headless GUI-style multi-page PDF snapshot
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
import select
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def _load_cluster_env() -> None:
    env_path = os.path.expanduser(os.environ.get("SPARK_CLUSTER_ENV", "~/.config/dgx-spark-toolkit/cluster.env"))
    try:
        raw_lines = Path(env_path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    parsed: dict[str, str] = {}
    for line in raw_lines:
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            continue
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            q = v[0]
            v = v[1:-1]
            if q == "'":
                parsed[k] = v
                continue
        v = re.sub(
            r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: os.environ.get(m.group(1) or m.group(2), parsed.get(m.group(1) or m.group(2), m.group(0))),
            v,
        )
        parsed[k] = v
    for k, v in parsed.items():
        if k not in os.environ:
            os.environ[k] = v


_load_cluster_env()

_TELEM_DIR = str(Path(__file__).resolve().parent)
if _TELEM_DIR not in sys.path:
    sys.path.insert(0, _TELEM_DIR)
try:
    import spark_env as _spark_env
except Exception:
    _spark_env = None

KEY_FILE = Path(os.path.expanduser(os.environ.get("SPARK_KEY_PATH", str(Path.home() / ".config/spark-local/inference.key"))))
QUEUE_STATUS_FILE = Path.home() / ".local/state/spark-queue/status"
_GATEWAY_URL_OVERRIDE: str | None = None


def _gateway_url() -> str:
    if _GATEWAY_URL_OVERRIDE:
        return _GATEWAY_URL_OVERRIDE.rstrip("/")
    env_gw = os.environ.get("SPARK_GATEWAY_URL", "").strip()
    if env_gw:
        return env_gw.rstrip("/")
    host = os.environ.get("GATEWAY_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = os.environ.get("GATEWAY_PORT", "4000").strip() or "4000"
    return f"http://{host}:{port}"


def _default_probe_urls() -> list[str]:
    gw = _gateway_url()
    cands = [
        os.environ.get("SPARK_TELEMETRY_URL", "").strip(),
        gw,
        os.environ.get("SPARK_BACKEND_URL", "").strip(),
        "http://127.0.0.1:8000",
        "http://127.0.0.1:4000",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:11434",
        "http://127.0.0.1:30000",
        "http://127.0.0.1:8888",
        "http://127.0.0.1:8889",
        "http://127.0.0.1:8199",
    ]
    out: list[str] = []
    for u in cands:
        u = u.rstrip("/")
        if u and u not in out:
            out.append(u)
    return out


def _can_sg_docker() -> bool:
    """Return True only if current user is a member of the 'docker' group (prevents password prompt hang)."""
    try:
        import grp
        import pwd
        user = pwd.getpwuid(os.getuid()).pw_name
        g = grp.getgrnam("docker")
        return (g.gr_gid in os.getgroups()) or (user in g.gr_mem)
    except Exception:
        return False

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


def _discover_inference_containers() -> list[str]:
    """Auto-discover running inference containers (vLLM, PlusTen, TensorFold, llama.cpp, SGLang, Ollama)."""
    found: list[str] = []
    cmds: list[list[str]] = [["docker", "ps", "--format", "{{.Names}}"]]
    if _can_sg_docker():
        cmds.append(["sg", "docker", "-c", "docker ps --format '{{.Names}}'"])
    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=1.5)
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    name = line.strip()
                    if name and any(tok in name.lower() for tok in ("ds41", "dsv41", "m5f", "tensorfold", "vllm", "llama", "sglang", "ollama")):
                        if name not in found:
                            found.append(name)
                return found
        except Exception:
            continue
    return found


def _discover_inference_container() -> str | None:
    """Return primary running inference container."""
    ctrs = _discover_inference_containers()
    for c in ctrs:
        if "vision" not in c.lower():
            return c
    return ctrs[0] if ctrs else None


def _fetch_vllm_recent_logs(container: str | None = None) -> list[dict]:
    ctr = container or _discover_inference_container()
    if not ctr:
        return []
    out = ""
    cmds: list[list[str]] = [["docker", "logs", "--tail", "260", ctr]]
    if _can_sg_docker():
        cmds.append(["sg", "docker", "-c", f"docker logs --tail 260 {shlex.quote(ctr)}"])
    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=2.5)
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
    ds41_req_ok = 0.0
    ds41_req_cancelled = 0.0
    ds41_req_error = 0.0
    ds41_prefix_exact = 0.0
    ds41_prefix_ckpt = 0.0
    ds41_prefix_resume = 0.0
    ds41_prefix_miss = 0.0
    ds41_vis_skipped = 0.0
    ds41_vis_cached = 0.0
    ds41_vis_encoded = 0.0
    m5f_slot_tokens_sum = 0.0
    m5f_slots_total = 0.0
    m5f_decode_engine_ms = 0.0
    m5f_decode_steps = 0.0
    m5f_has_metrics = False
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
        if line.startswith("ds41_requests_completed_total{"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    val = float(parts[1])
                    if 'outcome="ok"' in line:
                        ds41_req_ok += val
                    elif 'outcome="cancelled"' in line:
                        ds41_req_cancelled += val
                    elif 'outcome="error"' in line:
                        ds41_req_error += val
                except ValueError:
                    pass
            continue
        if line.startswith("ds41_prefix_requests_total{"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    val = float(parts[1])
                    if 'outcome="exact"' in line:
                        ds41_prefix_exact += val
                    elif 'outcome="checkpoint"' in line:
                        ds41_prefix_ckpt += val
                    elif 'outcome="resume"' in line:
                        ds41_prefix_resume += val
                    elif 'outcome="miss"' in line:
                        ds41_prefix_miss += val
                except ValueError:
                    pass
            continue
        if line.startswith("ds41_vision_images_total{"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    val = float(parts[1])
                    if 'result="skipped"' in line:
                        ds41_vis_skipped += val
                    elif 'result="cached"' in line:
                        ds41_vis_cached += val
                    elif 'result="encoded"' in line:
                        ds41_vis_encoded += val
                except ValueError:
                    pass
            continue
        if line.startswith("m5f_"):
            m5f_has_metrics = True
            if line.startswith("m5f_spec_verified_per_pos_total{"):
                pm = pos_re.search(line)
                parts = line.split()
                if pm and len(parts) >= 2:
                    try:
                        metrics[f"_m5f_pos_ver_{pm.group(1)}"] = float(parts[1])
                    except ValueError:
                        pass
                continue
            if line.startswith("m5f_slot_tokens{"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        m5f_slot_tokens_sum += float(parts[1])
                        m5f_slots_total += 1.0
                    except ValueError:
                        pass
                continue
            if line.startswith("m5f_decode_engine_ms_total{"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        m5f_decode_engine_ms += float(parts[1])
                    except ValueError:
                        pass
                continue
            if line.startswith("m5f_decode_steps_total{"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        m5f_decode_steps += float(parts[1])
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
    if m5f_has_metrics or any(k.startswith("m5f_") for k in metrics):
        runtime_info["engine"] = "plusten"
        runtime_info.setdefault("weight_format", "PlusTen FITQ2 3.5bpw")
        runtime_info.setdefault("kv_format", "FP8 KV Pool")
        metrics["_m5f_slot_tokens_sum"] = m5f_slot_tokens_sum
        metrics["_m5f_slots_total"] = m5f_slots_total
        metrics["_m5f_decode_engine_ms"] = m5f_decode_engine_ms
        metrics["_m5f_decode_steps"] = m5f_decode_steps
        metrics["_vllm_requests_done"] = vllm_req_total
    elif "vllm:generation_tokens_total" in metrics or any(k.startswith("vllm:") for k in metrics):
        runtime_info.setdefault("engine", "vllm")
        runtime_info.setdefault("weight_format", "vLLM")
        runtime_info.setdefault("kv_format", "KV Cache")
        metrics["_vllm_requests_done"] = vllm_req_total
        metrics["_vllm_errors"] = vllm_req_err
        metrics["_vllm_aborted"] = vllm_req_abort
        metrics["_vllm_prompt_computed"] = vllm_prompt_computed
        metrics["_vllm_prompt_cached_src"] = vllm_prompt_cached_src
        metrics["_vllm_tool_calls"] = vllm_tool_calls
    elif any(k.startswith("tensorfold:") for k in metrics):
        runtime_info.setdefault("engine", "tensorfold")
        runtime_info.setdefault("weight_format", "TensorFold EXL3")
        runtime_info.setdefault("kv_format", "FP8 MLA KV")
    elif any(k.startswith("ds41_") for k in metrics) or (ds41_req_ok + ds41_req_cancelled + ds41_req_error) > 0:
        runtime_info.setdefault("engine", "ds41fast")
        runtime_info.setdefault("weight_format", "ds41-fast Lossless")
        runtime_info.setdefault("kv_format", "VMM KV Pool")
        metrics["_ds41_req_ok"] = ds41_req_ok
        metrics["_ds41_req_cancelled"] = ds41_req_cancelled
        metrics["_ds41_req_error"] = ds41_req_error
        metrics["_ds41_prefix_exact"] = ds41_prefix_exact
        metrics["_ds41_prefix_ckpt"] = ds41_prefix_ckpt
        metrics["_ds41_prefix_resume"] = ds41_prefix_resume
        metrics["_ds41_prefix_miss"] = ds41_prefix_miss
        metrics["_ds41_vis_skipped"] = ds41_vis_skipped
        metrics["_ds41_vis_cached"] = ds41_vis_cached
        metrics["_ds41_vis_encoded"] = ds41_vis_encoded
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


def _extract_context_length(item: dict) -> int:
    if not isinstance(item, dict):
        return 0
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    for raw in (
        item.get("context_length"),
        item.get("max_model_len"),
        item.get("max_context_length"),
        meta.get("n_ctx_train"),
    ):
        try:
            val = int(raw or 0)
            if val > 0:
                return val
        except Exception:
            pass
    return 0


class TelemetryCollector:
    def __init__(self, explicit_url: str | None = None):
        self.explicit_url = explicit_url
        self.active_url: str | None = explicit_url
        self.hostname = socket.gethostname().split(".")[0]
        self._prev_ib: dict[str, tuple[int, int, float]] = {}
        self._prev_kv_sample: tuple[float, float, float] | None = None  # (ts, kv_in_use, gen_total)
        self._cached_model: str = ""
        self._cached_context_length: int = 0
        self._last_slow_ts: float = 0.0
        self._peer_s1_gpu_ts: float = 0.0
        self._peer_s1_gpu_cache: dict = {}
        self._peer_s1_gpu_backoff_until: float = 0.0
        self._peer_s1_cpu_cache: dict = {}
        self._peer_s1_cpu_tracker = _spark_env.CpuUsageTracker() if _spark_env is not None else None
        self._peer_s1_disk_ts: float = 0.0
        self._peer_s1_disk_cache: dict = {}
        self._peer_s1_disk_backoff_until: float = 0.0
        self._peer_s2_disk_ts: float = 0.0
        self._peer_s2_disk_cache: dict = {}
        self._peer_s2_disk_backoff_until: float = 0.0
        self._peer_s2_cpu_ts: float = 0.0
        self._peer_s2_cpu_cache: dict = {}
        self._peer_s2_cpu_backoff_until: float = 0.0
        self._cached_services: dict[str, str] = {}
        self._cached_recent: list[dict] = []
        self._cached_disk: dict = {}
        self._cached_gateway: dict = {}
        self._cached_env: dict = {}
        self._env_ts: float = 0.0
        self._env_model: str = ""
        self._cpu_tracker = _spark_env.CpuUsageTracker() if _spark_env is not None else None
        if self._cpu_tracker is not None:
            self._cpu_tracker.sample_pct()

    def _fetch_cpu(self) -> dict:
        if _spark_env is None:
            return {"available": False}
        try:
            return _spark_env.read_local_cpu(self._cpu_tracker)
        except Exception:
            return {"available": False}

    def _fetch_env(self, force: bool = False) -> dict:
        now = time.monotonic()
        cur_model = str((self._cached_gateway or {}).get("active_model") or self._cached_model or "")
        if (
            not force
            and self._cached_env
            and (now - self._env_ts) < 60.0
            and cur_model == self._env_model
        ):
            return dict(self._cached_env)

        key = _read_key()
        hdrs = {"Authorization": f"Bearer {key}"} if key else {}
        path = "/spark/env?refresh=1" if force else "/spark/env"
        try:
            req = urllib.request.Request(f"{_gateway_url()}{path}", headers=hdrs)
            with urllib.request.urlopen(req, timeout=4.0 if force else 2.0) as r:
                data = json.loads(r.read().decode("utf-8"))
                if isinstance(data, dict) and (data.get("nodes") or data.get("runtimes")):
                    self._cached_env = data
                    self._env_ts = now
                    self._env_model = cur_model
                    return dict(data)
        except Exception:
            pass

        if _spark_env is not None:
            try:
                gw_models = (self._cached_gateway or {}).get("models") if isinstance(self._cached_gateway, dict) else None
                data = _spark_env.collect_cluster_env(
                    models=gw_models if gw_models else None,
                    active_model=cur_model or None,
                    s2_env=None,
                    force=force,
                    allow_image_probe=False,
                )
                self._cached_env = data
                self._env_ts = now
                self._env_model = cur_model
                return dict(data)
            except Exception:
                pass
        return dict(self._cached_env)

    def _candidate_urls(self) -> list[str]:
        if self.explicit_url:
            return [self.explicit_url.rstrip("/")]
        urls: list[str] = []
        if self.active_url:
            urls.append(self.active_url.rstrip("/"))
        gw_backend = str((self._cached_gateway or {}).get("active_backend_url") or "").strip().rstrip("/")
        if gw_backend and gw_backend not in urls:
            urls.append(gw_backend)
        for u in _default_probe_urls():
            if u and u not in urls:
                urls.append(u)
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
                with urllib.request.urlopen(req, timeout=1.2) as r:
                    raw = r.read().decode("utf-8", errors="replace")
                metrics, info = _parse_prometheus(raw)
                got_metrics = bool(metrics or info)
            except Exception:
                pass

            got_models = False
            if not got_metrics or self._cached_model in ("", "Offline") or self._cached_context_length <= 0 or (time.monotonic() - self._last_slow_ts) > 15:
                try:
                    mreq = urllib.request.Request(f"{base}/v1/models", headers=headers)
                    with urllib.request.urlopen(mreq, timeout=1.0) as mr:
                        mdata = json.loads(mr.read().decode("utf-8"))
                        items = mdata.get("data") or []
                        if items:
                            loaded_item = next((x for x in items if x.get("spark_state") == "loaded"), None)
                            chosen = loaded_item or items[0]
                            new_model = chosen.get("id", self._cached_model)
                            ctx = _extract_context_length(chosen)
                            if new_model != self._cached_model:
                                self._cached_context_length = ctx
                            elif ctx > 0:
                                self._cached_context_length = ctx
                            self._cached_model = new_model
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
                    "context_length": self._cached_context_length,
                    "metrics": metrics,
                    "runtime": info,
                }
        return {"online": False, "endpoint": self.active_url or "none", "model": "Offline", "context_length": 0, "metrics": {}, "runtime": {}}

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

    @staticmethod
    def _parse_peer_s1_vitals(out: str, cpu_tracker=None) -> tuple[dict, dict]:
        gpu_res: dict = {}
        cpu_res: dict = {}
        if not out:
            return gpu_res, cpu_res
        if "---CPU---" in out:
            gpu_part, cpu_part = out.split("---CPU---", 1)
        else:
            gpu_part, cpu_part = out, ""

        gpu_lines = [ln.strip() for ln in gpu_part.splitlines() if ln.strip()]
        if gpu_lines:
            parts = [p.strip() for p in gpu_lines[0].split(",")]
            def _f(idx: int) -> float:
                try:
                    return float(parts[idx])
                except Exception:
                    return 0.0
            if len(parts) >= 4:
                gpu_res = {
                    "available": True,
                    "name": parts[0] if len(parts) > 0 else "NVIDIA GPU",
                    "util_pct": _f(1),
                    "temp_c": _f(2),
                    "power_w": _f(3),
                    "clock_mhz": _f(4),
                    "pstate": parts[5] if len(parts) > 5 else "?",
                }

        cpu_lines = [ln.strip() for ln in cpu_part.splitlines() if ln.strip()]
        if cpu_lines:
            util_pct = None
            temps: list[float] = []
            for ln in cpu_lines:
                if ln.startswith("cpu ") and cpu_tracker is not None:
                    util_pct = cpu_tracker.sample_pct(ln)
                else:
                    try:
                        v = float(ln)
                        c = (v / 1000.0) if v > 200.0 else v
                        if 0.0 < c < 140.0:
                            temps.append(c)
                    except ValueError:
                        pass
            temp_c = round(max(temps), 1) if temps else None
            if util_pct is not None or temp_c is not None:
                cpu_res = {
                    "available": True,
                    "util_pct": float(util_pct) if util_pct is not None else 0.0,
                    "temp_c": float(temp_c) if temp_c is not None else 0.0,
                    "_need_delta": util_pct is None,
                }
        return gpu_res, cpu_res

    def _fetch_peer_s1_vitals(self, s1_host: str) -> tuple[dict, dict]:
        now = time.monotonic()
        need_delta = bool(self._peer_s1_cpu_cache.get("_need_delta"))
        if self._peer_s1_gpu_cache and not need_delta and (now - self._peer_s1_gpu_ts) < 2.0:
            return dict(self._peer_s1_gpu_cache), dict(self._peer_s1_cpu_cache)
        if now < self._peer_s1_gpu_backoff_until:
            return {}, {}
        target = os.environ.get("SPARK_NODE1_HOST", "").strip() or s1_host.strip()
        if not target or target == self.hostname:
            return {}, {}
        remote_cmd = (
            "nvidia-smi --query-gpu=name,utilization.gpu,temperature.gpu,power.draw,clocks.gr,pstate "
            "--format=csv,noheader,nounits; echo '---CPU---'; head -n 1 /proc/stat; "
            "for z in /sys/class/thermal/thermal_zone*; do "
            "p=$(cat \"$z/device/path\" \"$z/device/firmware_node/path\" 2>/dev/null | head -n 1); "
            "t=$(cat \"$z/type\" 2>/dev/null); "
            "case \"$p:$t\" in *TS0P:*|*TS0E:*|*TS1P:*|*TS1E:*|*:x86_pkg_temp|*:cpu-thermal|*:cpu_thermal) cat \"$z/temp\" 2>/dev/null ;; esac; "
            "done"
        )
        try:
            out = subprocess.check_output(
                [
                    "ssh",
                    "-o", "BatchMode=yes",
                    "-o", "ConnectTimeout=1",
                    target,
                    remote_cmd,
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            ).strip()
            gpu_res, cpu_res = self._parse_peer_s1_vitals(out, self._peer_s1_cpu_tracker)
            if gpu_res or cpu_res:
                if gpu_res:
                    self._peer_s1_gpu_cache = gpu_res
                if cpu_res:
                    self._peer_s1_cpu_cache = cpu_res
                self._peer_s1_gpu_ts = now
                return dict(self._peer_s1_gpu_cache), dict(self._peer_s1_cpu_cache)
        except Exception:
            pass
        self._peer_s1_gpu_backoff_until = now + 15.0
        return {}, {}

    def _fetch_peer_s1_gpu(self, s1_host: str) -> dict:
        gpu_res, _ = self._fetch_peer_s1_vitals(s1_host)
        return gpu_res

    def _fetch_peer_s2_cpu(self) -> dict:
        now = time.monotonic()
        if self._peer_s2_cpu_cache and (now - self._peer_s2_cpu_ts) < 1.0:
            return dict(self._peer_s2_cpu_cache)
        if now < self._peer_s2_cpu_backoff_until:
            return {}
        peer_url = os.environ.get("PEER_MEM_URL", "http://10.77.0.2:4001/mem").strip()
        if not peer_url or peer_url.lower() in ("none", "off", "disabled", "false", "0"):
            self._peer_s2_cpu_backoff_until = now + 60.0
            return {}
        try:
            with urllib.request.urlopen(peer_url, timeout=0.8) as r:
                payload = json.loads(r.read().decode("utf-8"))
                c = payload.get("cpu") or {}
                d = payload.get("disk") or {}
                if isinstance(d, dict) and d.get("total_tb"):
                    self._peer_s2_disk_cache = d
                    self._peer_s2_disk_ts = now
                if isinstance(c, dict) and (c.get("available") or ("temp_c" in c)):
                    self._peer_s2_cpu_cache = c
                    self._peer_s2_cpu_ts = now
                    return dict(c)
        except Exception:
            pass
        self._peer_s2_cpu_backoff_until = now + 15.0
        return {}

    def _fetch_peer_s1_disk(self, s1_host: str) -> dict:
        now = time.monotonic()
        if self._peer_s1_disk_cache and (now - self._peer_s1_disk_ts) < 30.0:
            return dict(self._peer_s1_disk_cache)
        if now < self._peer_s1_disk_backoff_until:
            return {}
        target = os.environ.get("SPARK_NODE1_HOST", "").strip() or s1_host.strip()
        if not target or target == self.hostname:
            return {}
        py_cmd = (
            "python3 -c 'import os,shutil,json; "
            "p=os.path.expanduser(\"~/models\"); "
            "du=shutil.disk_usage(p if os.path.exists(p) else os.path.expanduser(\"~\")); "
            "tb=1024**4; "
            "print(json.dumps({\"total_tb\":round(du.total/tb,2),\"used_tb\":round(du.used/tb,2),"
            "\"free_tb\":round(du.free/tb,2),\"used_pct\":round(du.used/du.total*100,1) if du.total else 0.0}))'"
        )
        try:
            out = subprocess.check_output(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=1", target, py_cmd],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.5,
            ).strip()
            if out:
                d = json.loads(out)
                if isinstance(d, dict) and d.get("total_tb"):
                    self._peer_s1_disk_cache = d
                    self._peer_s1_disk_ts = now
                    return dict(d)
        except Exception:
            pass
        self._peer_s1_disk_backoff_until = now + 30.0
        return {}

    def _fetch_peer_s2_disk(self) -> dict:
        now = time.monotonic()
        if self._peer_s2_disk_cache and (now - self._peer_s2_disk_ts) < 15.0:
            return dict(self._peer_s2_disk_cache)
        if now < self._peer_s2_disk_backoff_until:
            return {}
        peer_url = os.environ.get("PEER_MEM_URL", "").strip()
        if not peer_url or peer_url.lower() in ("none", "off", "disabled", "false", "0"):
            self._peer_s2_disk_backoff_until = now + 60.0
            return {}
        try:
            with urllib.request.urlopen(peer_url, timeout=0.8) as r:
                d = json.loads(r.read().decode("utf-8")).get("disk") or {}
                if isinstance(d, dict) and d.get("total_tb"):
                    self._peer_s2_disk_cache = d
                    self._peer_s2_disk_ts = now
                    return dict(d)
        except Exception:
            pass
        self._peer_s2_disk_backoff_until = now + 30.0
        return {}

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
        try:
            req = urllib.request.Request(f"{_gateway_url()}/spark/cluster-mem", headers=hdrs)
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
            "s1_gpu": {},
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
        # Services (only show generic toolkit/cluster units that exist or are active)
        user_units = ["spark-gateway", "spark-node-mem", "warpgrid-model"]
        sys_units = ["open-webui", "caddy", "ollama"]
        svc: dict[str, str] = {}
        try:
            out = subprocess.run(
                ["systemctl", "--user", "is-active", *user_units],
                capture_output=True, text=True, timeout=2.0,
            ).stdout.splitlines()
            for u, st in zip(user_units, out):
                st_s = st.strip()
                if st_s == "active" or u == "spark-gateway":
                    svc[u] = st_s
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["systemctl", "is-active", *sys_units],
                capture_output=True, text=True, timeout=2.0,
            ).stdout.splitlines()
            for u, st in zip(sys_units, out):
                st_s = st.strip()
                if st_s == "active":
                    svc[u] = st_s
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
        active_ctrs = _discover_inference_containers()
        active_ctr = _discover_inference_container()
        for cname in active_ctrs:
            svc[cname] = "active"
        if active_ctrs:
            self._cached_services = svc

        gw_base = _gateway_url()
        try:
            key = _read_key()
            hdrs = {"Authorization": f"Bearer {key}"} if key else {}
            rreq = urllib.request.Request(f"{gw_base}/spark/recent", headers=hdrs)
            with urllib.request.urlopen(rreq, timeout=1.5) as rr:
                gw_reqs = json.loads(rr.read().decode("utf-8")).get("recent") or []
                if gw_reqs and any(r.get("req_id") for r in gw_reqs):
                    reqs = gw_reqs
        except Exception:
            pass

        if not reqs and active_ctr:
            reqs = _fetch_vllm_recent_logs(active_ctr)
        if not reqs:
            for unit in ("warpgrid-model", "deepseek-tp"):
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
                rreq = urllib.request.Request(f"{gw_base}/spark/recent", headers=hdrs)
                with urllib.request.urlopen(rreq, timeout=1.5) as rr:
                    reqs = json.loads(rr.read().decode("utf-8")).get("recent") or []
            except Exception:
                pass
        self._cached_recent = reqs[:12]
        # Gateway status & model catalog (for built-in model switcher & idle badge)
        try:
            key = _read_key()
            hdrs = {"Authorization": f"Bearer {key}"} if key else {}
            greq = urllib.request.Request(f"{gw_base}/spark/status", headers=hdrs)
            with urllib.request.urlopen(greq, timeout=1.2) as gr:
                gdata = json.loads(gr.read().decode("utf-8"))
                gdata["online"] = True
                self._cached_gateway = gdata
        except Exception:
            self._cached_gateway = {}
        self._last_slow_ts = time.monotonic()

    def sample(self) -> dict:
        now = time.monotonic()
        if (now - self._last_slow_ts) >= 5.0 or not self._cached_services:
            self._fetch_slow()

        wg = self._fetch_warpgrid()
        m = wg.get("metrics") or {}
        rt = wg.get("runtime") or {}
        engine = rt.get("engine") or (
            "plusten" if any(k.startswith("m5f_") for k in m)
            else "vllm" if "vllm:generation_tokens_total" in m
            else "tensorfold" if any(k.startswith("tensorfold:") for k in m)
            else "ds41fast" if any(k.startswith("ds41_") for k in m)
            else "llamacpp" if any(k.startswith("llamacpp:") for k in m)
            else "sglang" if any(k.startswith("sglang:") for k in m)
            else "warpgrid" if any(k.startswith("warpgrid_") for k in m)
            else "openai"
        )

        # Compute instantaneous live tok/s across all supported engines
        live_tps = 0.0
        if wg["online"]:
            if engine in ("vllm", "plusten"):
                gen_now = m.get("vllm:generation_tokens_total", 0.0)
                kv_now = m.get("m5f_kv_pool_chunks_used", m.get("vllm:kv_cache_usage_perc", 0.0))
                if self._prev_kv_sample is not None:
                    pts, _, pgen = self._prev_kv_sample
                    dt = max(0.05, now - pts)
                    dgen = gen_now - pgen
                    if dgen > 0 and (dgen / dt) <= 400.0:
                        live_tps = dgen / dt
                self._prev_kv_sample = (now, kv_now, gen_now)
            elif engine == "tensorfold":
                gen_now = m.get("tensorfold:generation_tokens_total", 0.0) + m.get("tensorfold:generation_tokens_running", 0.0)
                kv_now = m.get("tensorfold:kv_cache_usage_ratio", m.get("tensorfold:kv_cache_usage_perc", 0.0))
                if self._prev_kv_sample is not None:
                    pts, _, pgen = self._prev_kv_sample
                    dt = max(0.05, now - pts)
                    dgen = gen_now - pgen
                    if dgen > 0 and (dgen / dt) <= 500.0:
                        live_tps = dgen / dt
                self._prev_kv_sample = (now, kv_now, gen_now)
            elif engine == "ds41fast":
                gen_now = m.get("ds41_emitted_tokens_total", 0.0)
                kv_now = m.get("ds41_kv_used_tokens", 0.0)
                if self._prev_kv_sample is not None:
                    pts, _, pgen = self._prev_kv_sample
                    dt = max(0.05, now - pts)
                    dgen = gen_now - pgen
                    if dgen > 0 and (dgen / dt) <= 600.0:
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

        if engine == "plusten":
            kv_chunks_tot = m.get("m5f_kv_pool_chunks", 0.0)
            kv_chunks_used = m.get("m5f_kv_pool_chunks_used", 0.0)
            kv_pct = (kv_chunks_used / kv_chunks_tot * 100.0) if kv_chunks_tot > 0 else 0.0
            kv_cap = 2250000
            kv_used = int(round(m.get("_m5f_slot_tokens_sum", 0.0)))
            if kv_used <= 0 and kv_pct > 0:
                kv_used = int(round(kv_cap * kv_pct / 100.0))

            gen_total = int(m.get("vllm:generation_tokens_total", 0))
            prompt_total = int(m.get("vllm:prompt_tokens_total", 0))
            prompt_cached = int(m.get("vllm:prompt_tokens_cached_total", 0))
            prefix_pct = (prompt_cached / prompt_total * 100.0) if prompt_total > 0 else 0.0

            dec_ms = m.get("_m5f_decode_engine_ms", 0.0)
            decode_avg = (gen_total / (dec_ms / 1000.0)) if (dec_ms > 50.0 and gen_total > 0) else live_tps
            itl_ms = (1000.0 / decode_avg) if decode_avg > 0.1 else 0.0

            drafts = m.get("vllm:spec_decode_num_drafts_total", 0.0)
            draft_toks = m.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
            acc_toks = m.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
            spec_mean_a = (1.0 + acc_toks / drafts) if drafts > 0 else 0.0
            spec_acc_pct = (acc_toks / draft_toks * 100.0) if draft_toks > 0 else 0.0
            spec_pos_rates: list[float] = []
            for pos_i in range(6):
                da = m.get(f"_mtp_pos_acc_{pos_i}", 0.0)
                dv = m.get(f"_m5f_pos_ver_{pos_i}", 0.0)
                if dv > 0:
                    spec_pos_rates.append(round(min(100.0, max(0.0, da / dv * 100.0)), 1))

            active_slots = int(m.get("vllm:num_requests_running", 0))
            max_slots = int(m.get("_m5f_slots_total", 8) or 8)
            pending = int(m.get("vllm:num_requests_waiting", 0))
            req_total = int(m.get("_vllm_requests_done", m.get("vllm:request_success_total", 0))) + active_slots
            preemptions = int(m.get("m5f_kv_pool_preemptions_total", 0))

            rt_extra = dict(rt)
            rt_extra["copy_rounds"] = str(int(m.get("m5f_copy_rounds_total", 0)))
            rt_extra["prefix_ckpt_saved"] = str(int(m.get("m5f_prefix_ckpt_saved_total", 0)))
            rt_extra["kv_chunks"] = f"{int(kv_chunks_used)}/{int(kv_chunks_tot)}"

            engine_block = {
                "online": wg["online"],
                "endpoint": wg["endpoint"],
                "model": wg["model"],
                "engine": "plusten",
                "runtime": rt_extra,
                "uptime_s": 0.0,
                "load_s": 0.0,
                "decode_tps": round(decode_avg, 2),
                "live_tps": round(live_tps, 2),
                "prefill_tps": 0.0,
                "itl_ms": round(itl_ms, 1),
                "queue_wait_ms": 0.0,
                "preemptions": preemptions,
                "ttft_avg_ms": 0.0,
                "ttft_p50_ms": 0.0,
                "ttft_p95_ms": 0.0,
                "spec_mean_a": round(spec_mean_a, 2),
                "spec_accept_pct": round(spec_acc_pct, 1),
                "spec_pos_rates": spec_pos_rates,
                "prefix_hit_pct": round(prefix_pct, 1),
                "prefix_hit_tokens": prompt_cached,
                "prompt_tokens_total": prompt_total,
                "gen_tokens_total": gen_total,
                "active_slots": active_slots,
                "max_slots": max_slots,
                "requests_active": active_slots,
                "pending": pending,
                "requests_total": req_total,
                "errors_total": int(m.get("m5f_mem_refused_total", 0)),
                "cancelled_total": 0,
                "kv_tokens": kv_used,
                "kv_cap": kv_cap,
                "kv_pct": round(kv_pct, 1),
                "kv_compression": 0.0,
            }
        elif engine == "vllm":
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
        elif engine == "tensorfold":
            kv_cap = 1572864
            kv_util = m.get("tensorfold:kv_cache_usage_ratio", 0.0)
            if kv_util <= 0.0 and m.get("tensorfold:kv_cache_usage_perc", 0.0) > 0.0:
                kv_util = m.get("tensorfold:kv_cache_usage_perc", 0.0) / 100.0
            kv_used = int(round(kv_cap * kv_util))
            gen_total = int(m.get("tensorfold:generation_tokens_total", 0))
            prompt_total = int(m.get("tensorfold:prompt_tokens_total", 0))
            prompt_cached = int(m.get("tensorfold:prompt_tokens_cached_total", 0))
            prefix_pct = (prompt_cached / prompt_total * 100.0) if prompt_total > 0 else 0.0

            dec_s = m.get("tensorfold:request_decode_seconds_sum", m.get("tensorfold:request_decode_time_seconds_sum", 0.0))
            decode_avg = (gen_total / dec_s) if (dec_s > 0.01 and gen_total > 0) else live_tps

            prefill_s = m.get("tensorfold:request_prefill_seconds_sum", m.get("tensorfold:request_prefill_time_seconds_sum", 0.0))
            uncached_prompt = max(0, prompt_total - prompt_cached)
            prefill_tps = (uncached_prompt / prefill_s) if (prefill_s > 0.05 and uncached_prompt > 0) else 0.0

            ttft_cnt = m.get("tensorfold:time_to_first_token_seconds_count", 0.0)
            ttft_sum = m.get("tensorfold:time_to_first_token_seconds_sum", 0.0)
            ttft_avg_ms = (ttft_sum / ttft_cnt * 1000.0) if ttft_cnt > 0 else 0.0

            draft_toks = m.get("tensorfold:spec_decode_num_draft_tokens_total", m.get("tensorfold:mtp_drafted_total", 0.0))
            acc_toks = m.get("tensorfold:spec_decode_num_accepted_tokens_total", m.get("tensorfold:mtp_accepted_total", 0.0))
            rounds = m.get("tensorfold:decode_rounds_total", 0.0)
            spec_mean_a = (gen_total / rounds) if (rounds > 0 and gen_total > 0) else 0.0
            spec_acc_pct = (acc_toks / draft_toks * 100.0) if draft_toks > 0 else 0.0

            start_ts = m.get("tensorfold:process_start_time_seconds", 0.0)
            uptime_s = max(0.0, time.time() - start_ts) if start_ts > 1e9 else 0.0
            active_slots = int(m.get("tensorfold:num_requests_running", m.get("tensorfold:requests_running", 0)))
            pending = int(m.get("tensorfold:num_requests_waiting", m.get("tensorfold:requests_waiting", 0)))
            max_slots = int(m.get("tensorfold:lanes", 4) or 4)
            req_total = int(m.get("tensorfold:requests_started_total", 0))
            itl_ms = (1000.0 / decode_avg) if decode_avg > 0.1 else 0.0

            engine_block = {
                "online": wg["online"],
                "endpoint": wg["endpoint"],
                "model": wg["model"],
                "engine": "tensorfold",
                "runtime": rt,
                "uptime_s": uptime_s,
                "load_s": 0.0,
                "decode_tps": round(decode_avg, 2),
                "live_tps": round(live_tps, 2),
                "prefill_tps": round(prefill_tps, 1),
                "itl_ms": round(itl_ms, 1),
                "queue_wait_ms": 0.0,
                "preemptions": int(m.get("tensorfold:preemptions_total", 0)),
                "ttft_avg_ms": round(ttft_avg_ms, 1),
                "ttft_p50_ms": round(ttft_avg_ms, 1),
                "ttft_p95_ms": 0.0,
                "spec_mean_a": round(spec_mean_a, 2),
                "spec_accept_pct": round(spec_acc_pct, 1),
                "spec_pos_rates": [],
                "prefix_hit_pct": round(prefix_pct, 1),
                "prefix_hit_tokens": prompt_cached,
                "prompt_tokens_total": prompt_total,
                "gen_tokens_total": gen_total,
                "active_slots": active_slots,
                "max_slots": max_slots,
                "requests_active": active_slots,
                "pending": pending,
                "requests_total": req_total,
                "errors_total": int(m.get("tensorfold:request_failures_total", 0)),
                "cancelled_total": int(m.get("tensorfold:client_disconnections_total", 0)),
                "kv_tokens": kv_used,
                "kv_cap": kv_cap,
                "kv_pct": round(kv_util * 100.0, 1),
                "kv_compression": 0.0,
            }
        elif engine == "ds41fast":
            kv_cap = int(m.get("ds41_kv_pool_tokens", 4194304) or 4194304)
            kv_used = int(m.get("ds41_kv_used_tokens", 0))
            kv_pct = (kv_used / kv_cap * 100.0) if kv_cap > 0 else 0.0
            gen_total = int(m.get("ds41_emitted_tokens_total", 0))
            prompt_total = int(m.get("ds41_prompt_tokens_total", 0))
            prefix_reused = m.get("ds41_prefix_reused_tokens_total", 0.0)
            prefix_prefilled = m.get("ds41_prefix_prefilled_tokens_total", 0.0)
            if (prefix_reused + prefix_prefilled) > 0:
                prefix_pct = prefix_reused / (prefix_reused + prefix_prefilled) * 100.0
            else:
                p_hits = m.get("_ds41_prefix_exact", 0.0) + m.get("_ds41_prefix_ckpt", 0.0) + m.get("_ds41_prefix_resume", 0.0)
                p_miss = m.get("_ds41_prefix_miss", 0.0)
                prefix_pct = (p_hits / (p_hits + p_miss) * 100.0) if (p_hits + p_miss) > 0 else 0.0

            ttft_sum = m.get("ds41_time_to_first_token_seconds_sum", 0.0)
            ttft_cnt = m.get("ds41_time_to_first_token_seconds_count", 0.0)
            ttft_avg_ms = (ttft_sum / ttft_cnt * 1000.0) if ttft_cnt > 0 else 0.0

            dur_sum = m.get("ds41_request_duration_seconds_sum", 0.0)
            dec_s = max(0.0, dur_sum - ttft_sum)
            decode_avg = (gen_total / dec_s) if (dec_s > 0.05 and gen_total > 0) else live_tps
            prefill_tps = (prefix_prefilled / ttft_sum) if (ttft_sum > 0.05 and prefix_prefilled > 0) else 0.0
            itl_ms = (1000.0 / decode_avg) if decode_avg > 0.1 else 0.0

            spec_mean_a = m.get("ds41_avg_emitted_tokens_per_step", 0.0)
            if spec_mean_a <= 0.0 and m.get("ds41_avg_accepted_drafts_per_step", 0.0) > 0.0:
                spec_mean_a = 1.0 + m.get("ds41_avg_accepted_drafts_per_step", 0.0)
            draft_toks = m.get("ds41_draft_tokens_total", 0.0)
            acc_toks = m.get("ds41_accepted_tokens_total", 0.0)
            spec_acc_pct = (acc_toks / draft_toks * 100.0) if draft_toks > 0 else 0.0

            active_slots = int(m.get("ds41_active_slots", 0))
            max_slots = int(m.get("ds41_slots_total", 16) or 16)
            pending = int(m.get("ds41_queue_depth", 0))
            req_ok = int(m.get("_ds41_req_ok", 0))
            req_cancel = int(m.get("_ds41_req_cancelled", 0))
            req_err = int(m.get("_ds41_req_error", 0))
            num_faults = int(m.get("ds41_numerical_faults_total", 0))
            req_total = req_ok + req_cancel + req_err + active_slots

            rt_extra = dict(rt)
            rt_extra["sam_accepted_total"] = str(int(m.get("ds41_sam_accepted_total", 0)))
            rt_extra["numerical_faults_total"] = str(num_faults)
            rt_extra["vision_encoded"] = str(int(m.get("_ds41_vis_encoded", 0)))
            rt_extra["vision_cached"] = str(int(m.get("_ds41_vis_cached", 0)))

            engine_block = {
                "online": wg["online"],
                "endpoint": wg["endpoint"],
                "model": wg["model"],
                "engine": "ds41fast",
                "runtime": rt_extra,
                "uptime_s": 0.0,
                "load_s": 0.0,
                "decode_tps": round(decode_avg, 2),
                "live_tps": round(live_tps, 2),
                "prefill_tps": round(prefill_tps, 1),
                "itl_ms": round(itl_ms, 1),
                "queue_wait_ms": 0.0,
                "preemptions": 0,
                "ttft_avg_ms": round(ttft_avg_ms, 1),
                "ttft_p50_ms": round(ttft_avg_ms, 1),
                "ttft_p95_ms": 0.0,
                "spec_mean_a": round(spec_mean_a, 2),
                "spec_accept_pct": round(spec_acc_pct, 1),
                "spec_pos_rates": [],
                "prefix_hit_pct": round(prefix_pct, 1),
                "prefix_hit_tokens": int(prefix_reused),
                "prompt_tokens_total": prompt_total,
                "gen_tokens_total": gen_total,
                "active_slots": active_slots,
                "max_slots": max_slots,
                "requests_active": active_slots,
                "pending": pending,
                "requests_total": req_total,
                "errors_total": req_err + num_faults,
                "cancelled_total": req_cancel,
                "kv_tokens": kv_used,
                "kv_cap": kv_cap,
                "kv_pct": round(kv_pct, 1),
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

        ctx_len = int(wg.get("context_length") or 0)
        if ctx_len <= 0:
            gw_models = (self._cached_gateway.get("models") or []) if isinstance(self._cached_gateway, dict) else []
            matched_m = next((x for x in gw_models if x.get("id") == engine_block["model"]), None)
            if matched_m is None:
                matched_m = next((x for x in gw_models if x.get("spark_state") == "loaded"), None)
            if matched_m:
                ctx_len = _extract_context_length(matched_m)
        if ctx_len <= 0:
            ctx_len = _extract_context_length(rt)
        engine_block["context_length"] = ctx_len
        engine_block["uptime_s"] = _resolve_engine_uptime(
            float(engine_block.get("uptime_s") or 0.0),
            bool(engine_block.get("online")),
            m,
            self._cached_gateway,
        )

        local_gpu = self._fetch_gpu()
        gw_s1_gpu = cluster_mem.get("s1_gpu") or {}
        gw_s2_gpu = cluster_mem.get("s2_gpu") or {}
        s1_host = str((cluster_mem.get("s1") or {}).get("host") or "").strip()
        s2_host = str((cluster_mem.get("s2") or {}).get("host") or "").strip()
        node2_host = os.environ.get("SPARK_NODE2_HOST", "").strip()
        is_node2 = (
            (bool(s2_host) and self.hostname == s2_host)
            or (bool(node2_host) and self.hostname == node2_host)
        )
        is_node1 = (not is_node2) and ((not s1_host) or self.hostname == s1_host)
        gw_s1_cpu = cluster_mem.get("s1_cpu") or {}
        gw_s2_cpu = cluster_mem.get("s2_cpu") or {}
        s1_cpu_peer: dict = {}
        if is_node2:
            if gw_s1_gpu and gw_s1_cpu:
                s1_gpu = gw_s1_gpu
                s1_cpu_peer = gw_s1_cpu
            else:
                p_gpu, p_cpu = self._fetch_peer_s1_vitals(s1_host)
                s1_gpu = gw_s1_gpu if gw_s1_gpu else p_gpu
                s1_cpu_peer = gw_s1_cpu if gw_s1_cpu else p_cpu
            s2_gpu = local_gpu if local_gpu.get("available") else gw_s2_gpu
        elif is_node1:
            s1_gpu = local_gpu if local_gpu.get("available") else gw_s1_gpu
            s2_gpu = gw_s2_gpu
        else:
            s1_gpu = gw_s1_gpu if gw_s1_gpu else (local_gpu if local_gpu.get("available") else {})
            s2_gpu = gw_s2_gpu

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

        local_cpu = self._fetch_cpu()
        if is_node2:
            s1_cpu = {k: v for k, v in s1_cpu_peer.items() if k != "_need_delta"}
            s2_cpu = local_cpu if local_cpu.get("available") else gw_s2_cpu
        elif is_node1:
            s1_cpu = local_cpu if local_cpu.get("available") else gw_s1_cpu
            s2_cpu = gw_s2_cpu if gw_s2_cpu else (self._fetch_peer_s2_cpu() if cluster_mem.get("s2") else {})
        else:
            s1_cpu = gw_s1_cpu if gw_s1_cpu else (local_cpu if local_cpu.get("available") else {})
            s2_cpu = gw_s2_cpu
        cluster_cpu = {"s1": s1_cpu, "s2": s2_cpu}

        gw_s1_disk = cluster_mem.get("s1_disk") or {}
        gw_s2_disk = cluster_mem.get("s2_disk") or {}
        if is_node2:
            s1_disk = gw_s1_disk if gw_s1_disk else self._fetch_peer_s1_disk(s1_host)
            s2_disk = self._cached_disk if self._cached_disk else gw_s2_disk
        elif is_node1:
            s1_disk = self._cached_disk if self._cached_disk else gw_s1_disk
            s2_disk = gw_s2_disk if gw_s2_disk else (self._fetch_peer_s2_disk() if cluster_mem.get("s2") else {})
        else:
            s1_disk = gw_s1_disk if gw_s1_disk else self._cached_disk
            s2_disk = gw_s2_disk
        disk_nodes = [d for d in (s1_disk, s2_disk) if isinstance(d, dict) and d.get("total_tb")]
        if disk_nodes:
            dtot = round(sum(float(d.get("total_tb", 0.0)) for d in disk_nodes), 2)
            dused = round(sum(float(d.get("used_tb", 0.0)) for d in disk_nodes), 2)
            dfree = round(sum(float(d.get("free_tb", 0.0)) for d in disk_nodes), 2)
            comb_disk = {
                "total_tb": dtot,
                "used_tb": dused,
                "free_tb": dfree,
                "used_pct": round((dused / dtot * 100.0) if dtot > 0 else 0.0, 1),
            }
        else:
            comb_disk = dict(self._cached_disk)
        cluster_disk = {
            "s1": s1_disk,
            "s2": s2_disk,
            "combined": comb_disk,
        }

        # Fast 1s refresh of gateway /spark/recent during active generation so LIVE NOW banner stays smooth
        if engine_block["active_slots"] > 0 or any(r.get("finish") == "streaming" for r in self._cached_recent):
            try:
                key = _read_key()
                hdrs = {"Authorization": f"Bearer {key}"} if key else {}
                rreq = urllib.request.Request(f"{_gateway_url()}/spark/recent", headers=hdrs)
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

        env_data = self._fetch_env(force=False)
        gw_env_sum = cluster_mem.get("env_summary") if isinstance(cluster_mem, dict) else None
        if isinstance(gw_env_sum, dict) and gw_env_sum and isinstance(env_data, dict):
            if not env_data.get("summary"):
                env_data["summary"] = dict(gw_env_sum)

        return {
            "timestamp": datetime.now().astimezone().strftime("%H:%M:%S"),
            "host": self.hostname,
            "warpgrid": engine_block,
            "prompt_stats": prompt_stats,
            "gpu": local_gpu,
            "cluster_gpu": cluster_gpu,
            "cpu": local_cpu,
            "cluster_cpu": cluster_cpu,
            "memory": local_mem,
            "cluster_memory": cluster_mem,
            "rdma": self._fetch_rdma(),
            "disk": self._cached_disk,
            "cluster_disk": cluster_disk,
            "services": dict(self._cached_services),
            "gateway": dict(self._cached_gateway),
            "env": env_data,
            "queue_status": queue_status,
            "recent": list(self._cached_recent),
        }


def _resolve_engine_uptime(
    raw_uptime_s: float,
    online: bool,
    metrics: dict,
    gateway: dict | None,
    now_ts: float | None = None,
) -> float:
    if not online:
        return 0.0
    if raw_uptime_s and raw_uptime_s > 0.0:
        return float(raw_uptime_s)
    now = time.time() if now_ts is None else float(now_ts)
    proc_start = float((metrics or {}).get("process_start_time_seconds", 0.0) or 0.0)
    if proc_start > 1e9:
        return max(1.0, now - proc_start)
    if isinstance(gateway, dict) and gateway.get("state") == "loaded":
        trans_ts = float(gateway.get("last_transition_ts", 0.0) or 0.0)
        if trans_ts > 1e9:
            return max(1.0, now - trans_ts)
    return 0.0


def fmt_uptime(sec: float) -> str:
    if sec is None or sec <= 0:
        return "--"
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
# CLI / SSH TUI MODE (Enhanced Rich interactive dashboard + spark-switch)
# ============================================================================
_SPARK_UNI = "▁▂▃▄▅▆▇█"
_SPARK_ASC = " .:-=+*#"


def _sparkline(values, width: int = 24, max_val: float | None = None, ascii_mode: bool = False) -> str:
    chars = _SPARK_ASC if ascii_mode else _SPARK_UNI
    seq = list(values)[-width:]
    if not seq:
        return ("." if ascii_mode else "▁") * width
    hi = max_val if (max_val is not None and max_val > 0) else max(max(seq), 1e-6)
    out = []
    for v in seq:
        frac = min(1.0, max(0.0, float(v) / hi))
        idx = int(round(frac * (len(chars) - 1)))
        out.append(chars[idx])
    if len(out) < width:
        out = [chars[0]] * (width - len(out)) + out
    return "".join(out)


def _bar(pct: float, width: int = 16, ascii_mode: bool = False, warn: float = 75.0, crit: float = 90.0) -> str:
    pct_c = min(100.0, max(0.0, float(pct)))
    filled = int(round(pct_c / 100.0 * width))
    empty = max(0, width - filled)
    fill_ch = "#" if ascii_mode else "█"
    empty_ch = "-" if ascii_mode else "░"
    col = "red" if pct_c >= crit else ("yellow" if pct_c >= warn else "bright_green")
    return f"[{col}]{fill_ch * filled}[/][dim]{empty_ch * empty}[/]"


def _fmt_ctx_short(n) -> str:
    if not n:
        return "-"
    n = int(n)
    return f"{n / 1_000_000:.2f}M" if n >= 1_000_000 else f"{n // 1000}K"


def _gw_api_call(method: str, path: str, body: dict | None = None, timeout: float = 5.0) -> tuple[int, dict]:
    key = _read_key()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(_gateway_url() + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": {"message": raw[:200]}}
    except Exception as exc:
        return 0, {"error": {"message": str(exc)}}


def _format_env_oneliner(env: dict | None, cluster_mem: dict | None = None) -> tuple[str, int]:
    """Return (plain one-line Stack/CUDA summary, drift_count) for TUI, GUI, and PDF."""
    summary = {}
    if isinstance(env, dict) and isinstance(env.get("summary"), dict):
        summary = env["summary"]
    elif isinstance(cluster_mem, dict) and isinstance(cluster_mem.get("env_summary"), dict):
        summary = cluster_mem["env_summary"]
    if not summary:
        return ("", 0)
    parts: list[str] = []
    drv = str(summary.get("driver") or "").strip()
    if drv:
        parts.append(f"Driver {drv}")
    dc = str(summary.get("driver_cuda") or "").strip()
    hc = str(summary.get("host_cuda") or "").strip()
    if dc and hc:
        parts.append(f"CUDA drv {dc} / host {hc}")
    elif dc:
        parts.append(f"CUDA drv {dc}")
    elif hc:
        parts.append(f"CUDA host {hc}")
    act_lbl = str(summary.get("active_label") or "").strip()
    act_ver = str(summary.get("active_engine_version") or "").strip()
    act_cuda = str(summary.get("active_cuda") or "").strip()
    if act_lbl:
        eng_s = f"{act_lbl} {act_ver}".strip() if act_ver and act_ver not in act_lbl else act_lbl
        if act_cuda:
            eng_s += f" (CUDA {act_cuda})"
        parts.append(f"Active: {eng_s}")
    drift_cnt = int(summary.get("drift_count") or 0)
    return (" · ".join(parts), drift_cnt)


def _extract_graph_points(snap: dict) -> dict[str, list[float]]:
    """Compute the 4 GUI graph series vectors from a telemetry snapshot (shared by TUI & GUI)."""
    wg = snap.get("warpgrid") or {}
    gpu = snap.get("gpu") or {}
    cg = snap.get("cluster_gpu") or {}
    s1g = cg.get("s1") or {}
    s2g = cg.get("s2") or {}
    has_s1 = ("util_pct" in s1g) or ("power_w" in s1g)
    has_s2 = ("util_pct" in s2g) or ("power_w" in s2g)
    if not has_s1 and not has_s2 and gpu.get("available"):
        s1g = gpu
        has_s1 = True

    cc = snap.get("cluster_cpu") or {}
    s1c = cc.get("s1") or {}
    s2c = cc.get("s2") or {}
    local_cpu = snap.get("cpu") or {}
    has_c1 = bool(s1c.get("available") or ("util_pct" in s1c) or ("temp_c" in s1c))
    has_c2 = bool(s2c.get("available") or ("util_pct" in s2c) or ("temp_c" in s2c))
    if not has_c1 and not has_c2 and local_cpu.get("available"):
        s1c = local_cpu
        has_c1 = True

    rdma = snap.get("rdma") or []
    r0 = (float(rdma[0].get("rx_mbs", 0.0)) + float(rdma[0].get("tx_mbs", 0.0))) if len(rdma) > 0 else 0.0
    r1 = (float(rdma[1].get("rx_mbs", 0.0)) + float(rdma[1].get("tx_mbs", 0.0))) if len(rdma) > 1 else 0.0

    mem = snap.get("memory") or {}
    cm = snap.get("cluster_memory") or {}
    comb = cm.get("combined") or mem

    return {
        "tps": [float(wg.get("live_tps") or 0.0), float(wg.get("decode_tps") or 0.0)],
        "gpu": [
            float(s1g.get("util_pct", 0.0)) if has_s1 else 0.0,
            float(s2g.get("util_pct", 0.0)) if has_s2 else 0.0,
            float(s1g.get("temp_c", 0.0)) if has_s1 else 0.0,
            float(s2g.get("temp_c", 0.0)) if has_s2 else 0.0,
            float(s1c.get("util_pct", 0.0)) if has_c1 else 0.0,
            float(s2c.get("util_pct", 0.0)) if has_c2 else 0.0,
            float(s1c.get("temp_c", 0.0)) if has_c1 else 0.0,
            float(s2c.get("temp_c", 0.0)) if has_c2 else 0.0,
        ],
        "rdma": [r0, r1],
        "mem": [
            float(comb.get("used_gib", mem.get("used_gib", 0.0)) or 0.0),
            float(wg.get("kv_tokens") or 0.0) / 1000.0,
        ],
    }


def _default_pdf_path(
    snap: dict,
    now_dt: datetime | None = None,
    out_dir: Path | None = None,
) -> tuple[str, str]:
    """Return (default_pdf_path, formatted_captured_at) shared by GUI and TUI PDF export."""
    dt = now_dt or datetime.now().astimezone()
    captured_at = dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    wg = snap.get("warpgrid") or {}
    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(wg.get("model") or "cluster")).strip("-") or "cluster"
    target_dir = out_dir if out_dir is not None else (Path.home() / "Downloads")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(target_dir / f"spark-telemetry-{model_slug}-{dt.strftime('%Y%m%d-%H%M%S')}.pdf")
    return out_path, captured_at


def _freeze_rows_with_traces(recent_rows: list[dict], live_active_rec: dict | None = None) -> list[dict]:
    """Freeze recent inference rows + active live request and enrich with full gateway traces."""
    rows_src = [dict(r) for r in (recent_rows or [])]
    if live_active_rec:
        lrid = live_active_rec.get("req_id")
        if lrid and not any(r.get("req_id") == lrid for r in rows_src):
            rows_src.insert(0, dict(live_active_rec))
    key = _read_key()
    hdrs = {"Authorization": f"Bearer {key}"} if key else {}
    gw_base = _gateway_url()
    enriched: list[dict] = []
    for r in rows_src:
        rid = r.get("req_id")
        if rid and not r.get("prompt_full"):
            try:
                req = urllib.request.Request(f"{gw_base}/spark/trace/{rid}", headers=hdrs)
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


def _export_pdf_via_subprocess(
    snap: dict,
    out_path: str,
    history: list[dict] | None = None,
    rows: list[dict] | None = None,
    captured_at: str | None = None,
    hostname: str | None = None,
    timeout: float = 45.0,
) -> tuple[bool, str]:
    """Render the GUI-identical multi-page PDF in an isolated headless PyQt5 offscreen subprocess."""
    out_file = Path(out_path).expanduser()
    if not str(out_file).lower().endswith(".pdf"):
        out_file = Path(str(out_file) + ".pdf")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    final_path = str(out_file)

    payload = {
        "snap": snap,
        "history": list(history or []),
        "rows": list(rows or []),
        "captured_at": captured_at or datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "hostname": hostname or snap.get("host") or socket.gethostname().split(".")[0],
    }
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--_render-pdf-worker", final_path]
    if _GATEWAY_URL_OVERRIDE:
        cmd.extend(["--gateway-url", _GATEWAY_URL_OVERRIDE])
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"PDF render timed out after {int(timeout)}s"
    except Exception as exc:
        return False, str(exc)

    if proc.returncode != 0:
        combined = proc.stderr.decode("utf-8", errors="replace") + "\n" + proc.stdout.decode("utf-8", errors="replace")
        err_lines = [ln.strip() for ln in combined.splitlines() if ln.strip() and "propagateSizeHints" not in ln]
        return False, (err_lines[-1] if err_lines else f"PDF worker exited with code {proc.returncode}")
    if not out_file.is_file() or out_file.stat().st_size == 0:
        return False, "PDF worker exited without creating output file"
    return True, final_path


class TuiState:
    """Holds rolling sparkline history, interactive selection, Request Inspector, Stack & spark-switch state."""

    def __init__(self, compact: bool = True, ascii_mode: bool = False):
        self.compact_override: bool | None = bool(compact)
        self.ascii_mode: bool = ascii_mode
        self.paused: bool = False
        self.mode: str = "main"  # "main" | "inspect" | "switch" | "env"
        self.req_idx: int = 0
        self.switch_idx: int = 0
        self.inspect_scroll: int = 0
        self.inspect_trace: dict | None = None
        self.inspect_err: str = ""
        self.env_data: dict = {}
        self.switch_models: list[dict] = []
        self.switch_meta: dict = {}
        self.switch_busy: bool = False
        self.switch_target: str = ""
        self.switch_started_ts: float = 0.0
        self.pdf_busy: bool = False
        self.pdf_started_ts: float = 0.0
        self.pdf_last_path: str = ""
        self.banner_msg: str = ""
        self.banner_kind: str = "info"  # info | ok | warn | err
        self.banner_until: float = 0.0
        self._dirty: bool = False
        self.tps_hist: deque[float] = deque(maxlen=90)
        self.s1_util_hist: deque[float] = deque(maxlen=90)
        self.s2_util_hist: deque[float] = deque(maxlen=90)
        self.power_hist: deque[float] = deque(maxlen=90)
        self.rdma_hist: deque[float] = deque(maxlen=90)
        self.graph_hist: deque[dict[str, list[float]]] = deque(maxlen=300)
        self._lock = threading.Lock()

    def set_banner(self, msg: str, kind: str = "info", ttl: float = 12.0) -> None:
        with self._lock:
            self.banner_msg = msg
            self.banner_kind = kind
            self.banner_until = time.monotonic() + ttl
            self._dirty = True

    def consume_dirty(self) -> bool:
        with self._lock:
            was = self._dirty
            self._dirty = False
            return was

    def active_banner(self) -> tuple[str, str]:
        with self._lock:
            if self.switch_busy:
                el = max(0, int(time.monotonic() - self.switch_started_ts))
                return (f"Switching cluster to {self.switch_target}... ({el}s elapsed — non-interruptive)", "warn")
            if self.pdf_busy:
                el = max(0, int(time.monotonic() - self.pdf_started_ts))
                return (f"Exporting GUI-style PDF report... ({el}s)", "warn")
            if self.banner_msg and time.monotonic() < self.banner_until:
                return (self.banner_msg, self.banner_kind)
            return ("", "info")

    def record(self, snap: dict) -> None:
        wg = snap.get("warpgrid") or {}
        eff_tps = float(wg.get("live_tps") or 0.0)
        if eff_tps <= 0.1 and wg.get("active_slots", 0) > 0:
            eff_tps = float(wg.get("decode_tps") or 0.0)
        self.tps_hist.append(eff_tps)
        cg = snap.get("cluster_gpu") or {}
        s1g = cg.get("s1") or {}
        s2g = cg.get("s2") or {}
        if not s1g and not s2g:
            s1g = snap.get("gpu") or {}
        self.s1_util_hist.append(float(s1g.get("util_pct") or 0.0))
        self.s2_util_hist.append(float(s2g.get("util_pct") or 0.0))
        tot_w = float(cg.get("total_power_w") or 0.0)
        if tot_w <= 0.0:
            tot_w = float(s1g.get("power_w") or 0.0) + float(s2g.get("power_w") or 0.0)
        self.power_hist.append(tot_w)
        rdma_tot = sum(float(r.get("rx_mbs", 0.0)) + float(r.get("tx_mbs", 0.0)) for r in (snap.get("rdma") or []))
        self.rdma_hist.append(rdma_tot)
        self.graph_hist.append(_extract_graph_points(snap))

    def trigger_pdf_export(self, snap: dict, out_path: str | None = None) -> None:
        with self._lock:
            if self.pdf_busy:
                return
            self.pdf_busy = True
            self.pdf_started_ts = time.monotonic()
            self._dirty = True
            hist_copy = [dict(pt) for pt in self.graph_hist]

        snap_copy = json.loads(json.dumps(snap))
        now_dt = datetime.now().astimezone()
        if out_path:
            target_path = str(Path(out_path).expanduser())
            if not target_path.lower().endswith(".pdf"):
                target_path += ".pdf"
            captured_at = now_dt.strftime("%Y-%m-%d %H:%M:%S %Z")
        else:
            target_path, captured_at = _default_pdf_path(snap_copy, now_dt=now_dt)

        def _worker():
            try:
                recent_all = list(snap_copy.get("recent") or [])
                live_rec = next((r for r in recent_all if r.get("finish") == "streaming"), None)
                frozen_rows = _freeze_rows_with_traces(recent_all[:10], live_active_rec=live_rec)
                ok, res = _export_pdf_via_subprocess(
                    snap_copy,
                    target_path,
                    history=hist_copy,
                    rows=frozen_rows,
                    captured_at=captured_at,
                    hostname=snap_copy.get("host"),
                )
            except Exception as exc:
                ok, res, frozen_rows = False, str(exc), []
            with self._lock:
                self.pdf_busy = False
                if ok:
                    self.pdf_last_path = res
                self._dirty = True
            if ok:
                home_s = str(Path.home())
                disp = ("~" + res[len(home_s):]) if res.startswith(home_s + "/") else res
                self.set_banner(f"PDF saved: {disp} ({len(frozen_rows)} req row(s))", "ok", ttl=16.0)
            else:
                self.set_banner(f"PDF export failed: {res}", "err", ttl=18.0)

        threading.Thread(target=_worker, name="tui-pdf-export", daemon=True).start()

    def refresh_env(self, collector: TelemetryCollector | None = None, force: bool = False) -> None:
        path = "/spark/env?refresh=1" if force else "/spark/env"
        code, data = _gw_api_call("GET", path, timeout=5.0 if force else 2.5)
        if code == 200 and isinstance(data, dict) and (data.get("nodes") or data.get("runtimes")):
            with self._lock:
                self.env_data = data
            if force:
                self.set_banner("Refreshed cluster CUDA, driver, and runtime package versions.", "ok", ttl=5.0)
            return
        if collector is not None:
            fallback = collector._fetch_env(force=force)
            if fallback:
                with self._lock:
                    self.env_data = fallback
                return
        msg = (data.get("error") or {}).get("message") or f"HTTP {code}"
        self.set_banner(f"Environment probe unavailable: {msg}", "warn", ttl=6.0)

    def refresh_switch_catalog(self) -> None:
        code, st = _gw_api_call("GET", "/spark/status", timeout=3.0)
        if code == 200:
            models = list(st.get("models") or [])
            with self._lock:
                self.switch_models = models
                self.switch_meta = st
                if self.switch_idx >= len(models):
                    self.switch_idx = max(0, len(models) - 1)
        else:
            msg = (st.get("error") or {}).get("message") or f"HTTP {code}"
            self.set_banner(f"Gateway {_gateway_url()}/spark/status unavailable: {msg}", "err", ttl=8.0)

    def open_inspector(self, recent: list[dict]) -> None:
        if not recent:
            self.set_banner("No recent requests to inspect yet.", "warn", ttl=4.0)
            return
        idx = min(max(0, self.req_idx), len(recent) - 1)
        rec = dict(recent[idx])
        rid = rec.get("req_id")
        self.inspect_err = ""
        if rid:
            code, data = _gw_api_call("GET", f"/spark/trace/{rid}", timeout=2.5)
            if code == 200 and isinstance(data.get("trace"), dict):
                rec = data["trace"]
            elif code != 200:
                self.inspect_err = f"Trace fetch HTTP {code}; showing summary row."
        self.inspect_trace = rec
        self.inspect_scroll = 0
        self.mode = "inspect"

    def trigger_switch(self, model_id: str) -> None:
        with self._lock:
            if self.switch_busy:
                return
            self.switch_busy = True
            self.switch_target = model_id
            self.switch_started_ts = time.monotonic()

        def _worker():
            t0 = time.monotonic()
            code, res = _gw_api_call("POST", "/spark/switch", {"model": model_id, "wait": True}, timeout=1860.0)
            dt = time.monotonic() - t0
            with self._lock:
                self.switch_busy = False
                self.switch_target = ""
            if code == 200:
                self.set_banner(f"READY: {res.get('active_model') or model_id} loaded in {dt:.1f}s", "ok", ttl=18.0)
            else:
                msg = (res.get("error") or {}).get("message") or str(res)
                self.set_banner(f"Switch failed (HTTP {code}, {dt:.1f}s): {msg}", "err", ttl=20.0)
            self.refresh_switch_catalog()

        threading.Thread(target=_worker, name="tui-spark-switch", daemon=True).start()

    def trigger_unload(self) -> None:
        with self._lock:
            if self.switch_busy:
                return
            self.switch_busy = True
            self.switch_target = "UNLOAD"
            self.switch_started_ts = time.monotonic()

        def _worker():
            code, res = _gw_api_call("POST", "/spark/unload", {"force": False}, timeout=180.0)
            with self._lock:
                self.switch_busy = False
                self.switch_target = ""
            if code == 200:
                self.set_banner("UNLOADED: cluster GPUs are idle.", "ok", ttl=14.0)
            else:
                msg = (res.get("error") or {}).get("message") or str(res)
                self.set_banner(f"Unload failed (HTTP {code}): {msg}", "err", ttl=16.0)
            self.refresh_switch_catalog()

        threading.Thread(target=_worker, name="tui-spark-unload", daemon=True).start()


def _build_key_legend(entries: list[tuple[str, str, str]], prefix: str = "Keys"):
    """Build a markup-safe htop/btop-style key legend bar (never swallows brackets)."""
    from rich.panel import Panel
    from rich.text import Text

    style_map = {
        "cyan": "bold black on cyan",
        "bright_cyan": "bold black on bright_cyan",
        "yellow": "bold black on yellow",
        "green": "bold black on bright_green",
        "red": "bold white on red",
        "dim": "bold white on grey23",
    }
    txt = Text()
    if prefix:
        txt.append(f"{prefix}: ", style="bold dim")
    for idx, (key, label, tone) in enumerate(entries):
        if idx > 0:
            txt.append("  ")
        txt.append(f" {key} ", style=style_map.get(tone, "bold black on cyan"))
        txt.append(f" {label}", style="white")
    return Panel(txt, border_style="cyan", padding=(0, 1))


def _build_inspector_view(state: TuiState, width: int):
    from rich.console import Group
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    rec = state.inspect_trace or {}
    fin = str(rec.get("finish") or "stop")
    fin_col = "bright_cyan" if fin == "streaming" else ("magenta" if "tool" in fin else ("bright_green" if fin in ("stop", "done", "active") else "yellow"))
    hdr = Text.from_markup(
        f"[bold magenta]🔍 REQUEST INSPECTOR[/]   "
        f"[bold white]{escape(str(rec.get('model') or 'unknown'))}[/]   "
        f"[dim]{escape(str(rec.get('req_id') or 'log-only'))} · {escape(str(rec.get('endpoint') or ''))} · {escape(str(rec.get('time') or ''))}[/]   "
        f"[bold {fin_col}][{escape(fin.upper())}][/]"
    )

    meta = Table(expand=True, box=None, padding=(0, 1))
    meta.add_column("Tokens & Cache")
    meta.add_column("Latency & Speed")
    meta.add_column("Conversation & Params")

    pr = int(rec.get("prompt") or 0)
    ca = int(rec.get("cached") or 0)
    hit = float(rec.get("hit_pct") or (ca / pr * 100.0 if pr > 0 else 0.0))
    gen = int(rec.get("gen") or 0)
    ttft_ms = float(rec.get("ttft_ms") or 0.0)
    ttft_s = f"{ttft_ms / 1000:.2f}s" if ttft_ms >= 1000 else f"{ttft_ms:.0f}ms"
    params = rec.get("params") or {}
    pstr = escape(" · ".join(f"{k}={v}" for k, v in params.items())) if params else "engine defaults"
    roles = rec.get("roles") or {}
    rstr = escape(" · ".join(f"{k}:{v}" for k, v in roles.items())) if roles else f"slot {rec.get('slot', 0)}"

    meta.add_row(
        f"Prompt: [bold]{pr:,}[/] ([green]{ca:,} cached · {hit:.0f}%[/])\n"
        f"Output: [bold bright_green]{gen:,}[/] tok ({rec.get('reasoning_chars', 0):,}r / {rec.get('output_chars', 0):,}c) · Total [bold cyan]{pr + gen:,}[/]",
        f"Decode: [bold bright_green]{float(rec.get('tps') or 0):.2f} tok/s[/] · TTFT [cyan]{ttft_s}[/]\n"
        f"Prefill: {float(rec.get('prefill_tps') or 0):.0f} t/s · E2E {float(rec.get('total_s') or 0):.2f}s",
        f"Turns: {rec.get('turns', 0)} ({rstr}) · Tools: {rec.get('tools', 0)} avail / {len(rec.get('tool_calls') or [])} called\n"
        f"Params: [dim]{pstr}[/]",
    )

    lines: list[str] = []
    if state.inspect_err:
        lines.append(f"[yellow]! {escape(state.inspect_err)}[/]")
    prompt_txt = rec.get("prompt_full") or rec.get("prompt_preview") or rec.get("prompt_topic") or "(not captured)"
    lines.append("[bold cyan]── PROMPT ──[/]")
    for ln in str(prompt_txt).splitlines()[:60]:
        lines.append(escape(ln[: max(60, width - 8)]))

    tcalls = rec.get("tool_calls") or []
    if tcalls:
        lines.append("")
        lines.append(f"[bold magenta]── TOOL CALLS ({len(tcalls)}) ──[/]")
        for tc in tcalls[:12]:
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = escape(str(fn.get("name") or tc.get("name") or "?"))
            args = escape(str(fn.get("arguments") or tc.get("arguments") or "")[: max(60, width - 20)])
            lines.append(f"[bold]{name}[/]({args})")

    r_txt = rec.get("reasoning_text") or rec.get("reasoning_full") or rec.get("reasoning_preview") or ""
    if r_txt:
        lines.append("")
        lines.append("[bold yellow]── REASONING ──[/]")
        for ln in str(r_txt).splitlines()[:60]:
            lines.append(f"[dim]{escape(ln[: max(60, width - 8)])}[/]")

    o_txt = rec.get("output_text") or rec.get("output_full") or rec.get("output_preview") or rec.get("live_snippet") or "(empty)"
    lines.append("")
    lines.append("[bold bright_green]── OUTPUT ──[/]")
    for ln in str(o_txt).splitlines()[:80]:
        lines.append(escape(ln[: max(60, width - 8)]))

    max_scroll = max(0, len(lines) - 18)
    state.inspect_scroll = min(max(0, state.inspect_scroll), max_scroll)
    window = lines[state.inspect_scroll : state.inspect_scroll + 20]
    body_txt = Text.from_markup("\n".join(window))
    footer_panel = _build_key_legend([
        ("↑/↓", f"Scroll ({state.inspect_scroll + 1}-{min(len(lines), state.inspect_scroll + len(window))}/{len(lines)})", "cyan"),
        ("r", "Refresh Trace", "cyan"),
        ("Esc / b", "Back to Dashboard", "bright_cyan"),
        ("q", "Quit", "red"),
    ])
    return Group(
        Panel(hdr, border_style="magenta"),
        Panel(meta, title="[bold]Metrics & Parameters[/]", border_style="cyan"),
        Panel(body_txt, title="[bold]Trace Payload[/]", border_style="blue"),
        footer_panel,
    )


def _build_switch_view(state: TuiState):
    from rich.console import Group
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    st = state.switch_meta or {}
    leases = int(st.get("active_leases") or 0)
    waiting = int(st.get("waiting_requests") or 0)
    lease_col = "yellow" if leases > 0 else "bright_green"
    hdr = Text.from_markup(
        f"[bold yellow]⇄ SPARK-SWITCH MODEL MANAGER[/]   "
        f"State: [bold]{escape(str(st.get('state', '?')))}[/]   "
        f"Active: [bold bright_green]{escape(str(st.get('active_model') or 'none'))}[/]   "
        f"Leases: [bold {lease_col}]{leases}[/]   Waiting: {waiting}"
    )

    tbl = Table(expand=True, show_header=True, header_style="bold yellow")
    tbl.add_column("", width=2)
    tbl.add_column("State", width=10, no_wrap=True)
    tbl.add_column("Model ID", no_wrap=True)
    tbl.add_column("Port", justify="right", width=6, no_wrap=True)
    tbl.add_column("Ctx", justify="right", width=7, no_wrap=True)
    tbl.add_column("Nodes", justify="center", width=6)
    tbl.add_column("Status", width=8)
    tbl.add_column("Aliases")

    models = state.switch_models or []
    for i, m in enumerate(models):
        cur = i == state.switch_idx
        ptr = "[bold yellow]▸[/]" if cur else " "
        ms = m.get("spark_state") or "unloaded"
        ms_s = (
            f"[bold bright_green]{ms}[/]" if ms == "loaded"
            else f"[bold cyan]{ms}[/]" if ms in ("loading", "draining")
            else f"[dim]{ms}[/]"
        )
        mid = escape(str(m.get("id", "")))
        mid_s = f"[bold reverse white] {mid} [/]" if cur else (f"[bold white]{mid}[/]" if ms == "loaded" else mid)
        ver_s = "[green]live[/]" if m.get("verified_live") else "[dim]staged[/]"
        port_s = str(m.get("port") or 8000)
        aliases = escape(", ".join((m.get("aliases") or [])[:4]))
        tbl.add_row(ptr, ms_s, mid_s, port_s, _fmt_ctx_short(m.get("context_length")), f"{len(m.get('nodes') or [])}x", ver_s, f"[dim]{aliases}[/]")

    items = [Panel(hdr, border_style="yellow")]
    bmsg, bkind = state.active_banner()
    if bmsg:
        bcol = {"ok": "bright_green", "warn": "yellow", "err": "red"}.get(bkind, "cyan")
        items.append(Panel(Text.from_markup(f"[bold {bcol}]{escape(bmsg)}[/]"), border_style=bcol))
    if leases > 0:
        items.append(Panel(Text.from_markup(f"[yellow]⚠ {leases} active request lease(s) in flight — switching will wait cleanly for active requests to finish.[/]"), border_style="yellow"))
    if not models:
        items.append(Panel(Text.from_markup("[dim]No enabled models found. Edit gateway/models.json and set \"enabled\": true, then run 'spark-switch reload'.[/]"), border_style="dim"))
    items.append(Panel(tbl, title=f"[bold]Approved Cluster Models ({escape(_gateway_url())})[/]", border_style="cyan"))
    items.append(_build_key_legend([
        ("↑/↓", "Select Model", "yellow"),
        ("Enter", "Switch (Safe)", "green"),
        ("u", "Unload GPU", "yellow"),
        ("r", "Refresh", "cyan"),
        ("Esc / m", "Back to Dashboard", "bright_cyan"),
        ("q", "Quit", "red"),
    ]))
    return Group(*items)


def _build_env_view(snap: dict, state: TuiState | None = None, width: int = 140):
    from rich.console import Group
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    env = (state.env_data if (state is not None and state.env_data) else None) or (snap.get("env") or {})
    nodes = env.get("nodes") or {}
    s1 = nodes.get("s1") or {}
    s2 = nodes.get("s2") or {}
    runtimes = env.get("runtimes") or []
    drift = env.get("drift") or []
    notes = env.get("notes") or []

    sync_badge = (
        f"[bold yellow]⚠ {len(drift)} DRIFT[/]"
        if drift
        else ("[bold bright_green]● N1↔N2 IN SYNC[/]" if s2 else "[cyan]● SINGLE NODE[/]")
    )
    ts = escape(str(env.get("collected_at") or snap.get("timestamp") or ""))
    hdr = Text.from_markup(
        f"[bold cyan]⚙ CLUSTER STACK, CUDA & MODEL RUNTIME VERSIONS[/]   "
        f"{sync_badge}   [dim]Active: {escape(str(env.get('active_model') or (snap.get('warpgrid') or {}).get('model') or 'none'))} · {ts}[/]"
    )

    items = [Panel(hdr, border_style="yellow" if drift else "cyan")]
    if state is not None:
        bmsg, bkind = state.active_banner()
        if bmsg:
            bcol = {"ok": "bright_green", "warn": "yellow", "err": "red"}.get(bkind, "cyan")
            items.append(Panel(Text.from_markup(f"[bold {bcol}]{bmsg}[/]"), border_style=bcol))

    if drift or notes:
        alert_lines = []
        for d in drift:
            alert_lines.append(f"[bold yellow]⚠ DRIFT ({escape(str(d.get('scope', '')))}):[/] {escape(str(d.get('message', '')))}")
        for n in notes:
            alert_lines.append(f"[cyan]ⓘ[/] [dim]{escape(str(n.get('message', '')))}[/]")
        items.append(Panel(Text.from_markup("\n".join(alert_lines)), border_style="yellow" if drift else "dim"))

    narrow = width < 115
    if narrow:
        rt_blocks = []
        for rt in runtimes:
            act = bool(rt.get("active"))
            lbl = escape(str(rt.get("label") or rt.get("family") or "?"))
            ver = escape(str(rt.get("engine_version") or ""))
            cuda_v = escape(str(rt.get("cuda_version") or "—"))
            cuda_note = escape(str(rt.get("cuda_note") or ""))
            sync_v = str(rt.get("nodes_sync") or "unknown")
            sync_s = (
                "[green]MATCH[/]" if sync_v == "match"
                else "[bold yellow]DRIFT[/]" if sync_v == "drift"
                else "[dim]N1 only[/]" if sync_v == "s1_only"
                else "[dim]—[/]"
            )
            m_list = [str(x) for x in (rt.get("models") or [])]
            m_str = (f"{m_list[0]}, {m_list[1]} +{len(m_list) - 2}" if len(m_list) > 2 else ", ".join(m_list)) or "—"
            pkgs = rt.get("packages") or {}
            pkg_chips = [f"[cyan]{escape(str(k))}[/]={escape(str(v))}" for k, v in pkgs.items() if k not in ("Engine", "CUDA")]
            if rt.get("packages_pending"):
                pkg_chips.append("[dim](pip probe waits for idle)[/]")
            pkg_str = " · ".join(pkg_chips) or "[dim]—[/]"
            hdr_lbl = f"[bold bright_green]● {lbl}[/]" if act else f"[bold white]{lbl}[/]"
            ver_s = f" [dim]{ver}[/]" if ver else ""
            cn_s = f" [dim]({cuda_note})[/]" if cuda_note else ""
            rt_blocks.append(
                Text.from_markup(
                    f"{hdr_lbl}{ver_s}  [bold cyan]CUDA {cuda_v}[/]{cn_s}  {sync_s}\n"
                    f"  [dim]Models:[/] {escape(m_str)}\n"
                    f"  [dim]Pkgs:[/]   {pkg_str}"
                )
            )
        items.append(Panel(Group(*rt_blocks) if rt_blocks else Text("No runtimes detected"), title="[bold]Model Runtimes & Package Versions[/]", border_style="bright_green" if any(r.get("active") for r in runtimes) else "cyan"))
    else:
        rtab = Table(expand=True, show_header=True, header_style="bold cyan")
        rtab.add_column("Runtime", ratio=1, min_width=16)
        rtab.add_column("Models", ratio=1, min_width=18)
        rtab.add_column("CUDA", width=13, no_wrap=True)
        rtab.add_column("Key Model Packages", ratio=3, min_width=36)
        rtab.add_column("N1↔N2", width=7, justify="center", no_wrap=True)

        for rt in runtimes:
            act = bool(rt.get("active"))
            lbl = escape(str(rt.get("label") or rt.get("family") or "?"))
            ver = escape(str(rt.get("engine_version") or ""))
            rt_col = (
                f"[bold bright_green]● {lbl}[/]\n[dim]{ver}[/]"
                if act
                else f"[bold white]{lbl}[/]\n[dim]{ver}[/]"
            )
            m_list = [str(x) for x in (rt.get("models") or [])]
            m_str = (f"{m_list[0]}, {m_list[1]} +{len(m_list) - 2}" if len(m_list) > 2 else ", ".join(m_list)) or "—"
            cuda_v = escape(str(rt.get("cuda_version") or "—"))
            cuda_note = escape(str(rt.get("cuda_note") or ""))
            cuda_col = f"[bold cyan]{cuda_v}[/]" + (f"\n[dim]{cuda_note}[/]" if cuda_note else "")

            pkgs = rt.get("packages") or {}
            pkg_chips = [f"[cyan]{escape(str(k))}[/]={escape(str(v))}" for k, v in pkgs.items() if k not in ("Engine", "CUDA")]
            if rt.get("packages_pending"):
                pkg_chips.append("[dim](pip probe waits for idle)[/]")
            pkg_str = " · ".join(pkg_chips) or "[dim]—[/]"

            sync_v = str(rt.get("nodes_sync") or "unknown")
            sync_s = (
                "[green]MATCH[/]" if sync_v == "match"
                else "[bold yellow]DRIFT[/]" if sync_v == "drift"
                else "[dim]N1 only[/]" if sync_v == "s1_only"
                else "[dim]—[/]"
            )
            rtab.add_row(rt_col, escape(m_str), cuda_col, pkg_str, sync_s)

        items.append(Panel(rtab, title="[bold]Model Runtimes & Package Versions[/]", border_style="bright_green" if any(r.get("active") for r in runtimes) else "cyan"))

    s1_name = escape(str(s1.get("host") or "node-1"))
    s2_name = escape(str(s2.get("host") or "node-2"))
    ntab = Table(expand=True, show_header=True, header_style="bold blue")
    ntab.add_column("Host Component", width=20, no_wrap=True)
    ntab.add_column(f"Node 1 ({s1_name})" if s2 else f"Node ({s1_name})", ratio=1)
    if s2:
        ntab.add_column(f"Node 2 ({s2_name})", ratio=1)
        ntab.add_column("Sync", width=7, justify="center", no_wrap=True)

    rows_spec = [
        ("GPU", "gpu_name"),
        ("NVIDIA Driver", "driver"),
        ("Driver Max CUDA", "driver_cuda"),
        ("Host CUDA SDK", "host_cuda"),
        ("nvcc / cudart", "_nvcc_cudart"),
        ("DGX OS / Kernel", "_os_kernel"),
        ("Docker / Toolkit", "_docker_ctk"),
        ("RDMA (rdma-core)", "rdma_core"),
        ("WarpGrid / NCCL", "_wg_nccl"),
        ("Host Python", "python"),
    ]

    def _fmt_node_val(node: dict, key: str) -> str:
        if not node:
            return "—"
        if key == "_nvcc_cudart":
            nv = node.get("nvcc") or ""
            cr = node.get("cudart") or ""
            return " / ".join(x for x in (f"nvcc {nv}" if nv else "", f"cudart {cr}" if cr else "") if x) or "—"
        if key == "_os_kernel":
            dgx = node.get("dgx_os") or ""
            kern = node.get("kernel") or ""
            return " · ".join(x for x in (f"DGX OS {dgx}" if dgx else "", kern) if x) or "—"
        if key == "_docker_ctk":
            dk = node.get("docker") or ""
            ctk = node.get("container_toolkit") or ""
            return " / ".join(x for x in (f"Docker {dk}" if dk else "", f"ctk {ctk}" if ctk else "") if x) or "—"
        if key == "_wg_nccl":
            wg = node.get("warpgrid") or ""
            nc = node.get("nccl_host") or ""
            return " / ".join(x for x in (f"wg {wg}" if wg else "", f"NCCL {nc}" if nc else "") if x) or "—"
        return str(node.get(key) or "—")

    for label, key in rows_spec:
        v1 = _fmt_node_val(s1, key)
        if s2:
            v2 = _fmt_node_val(s2, key)
            ok = (v1 == v2) or (v1 == "—") or (v2 == "—")
            st_s = "[green]OK[/]" if ok else "[bold yellow]DIFF[/]"
            ntab.add_row(label, escape(v1), escape(v2), st_s)
        else:
            ntab.add_row(label, escape(v1))

    s1_ml = s1.get("host_ml_packages") or {}
    s2_ml = s2.get("host_ml_packages") or {}
    if s1_ml or s2_ml:
        v1 = ", ".join(f"{k}={v}" for k, v in sorted(s1_ml.items())) or "none"
        if s2:
            v2 = ", ".join(f"{k}={v}" for k, v in sorted(s2_ml.items())) or "none"
            ntab.add_row("Host ML Packages", escape(v1), escape(v2), "[green]OK[/]" if v1 == v2 else "[bold yellow]DIFF[/]")
        else:
            ntab.add_row("Host ML Packages", escape(v1))

    items.append(Panel(ntab, title="[bold]Cluster Host Stack (Driver, CUDA, OS & Fabric)[/]", border_style="blue"))

    if state is not None:
        pdf_busy = bool(state.pdf_busy)
        items.append(_build_key_legend([
            ("s", "Saving…" if pdf_busy else "Save PDF", "yellow" if pdf_busy else "green"),
            ("r", "Force Refresh", "cyan"),
            ("e / Esc", "Back to Dashboard", "bright_cyan"),
            ("q", "Quit", "red"),
        ]))
    else:
        items.append(_build_key_legend([
            ("e", "CUDA/Stack", "bright_cyan"),
            ("m", "Switch Model", "yellow"),
            ("s", "Save PDF", "green"),
            ("Enter", "Inspect Prompt", "cyan"),
            ("q", "Quit", "red"),
        ], prefix="Live TUI Keys"))

    return Group(*items)


def build_rich_view(snap: dict, state: TuiState | None = None, width: int = 140, height: int = 45, compact_default: bool = True):
    from rich.console import Group
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    if state is not None:
        if state.mode == "inspect":
            return _build_inspector_view(state, width)
        if state.mode == "switch":
            return _build_switch_view(state)
        if state.mode == "env":
            return _build_env_view(snap, state=state, width=width)

    ascii_mode = bool(state.ascii_mode) if state else False
    compact = (
        state.compact_override
        if (state is not None and state.compact_override is not None)
        else (compact_default or (width < 114))
    )

    wg = snap["warpgrid"]
    gpu = snap["gpu"]
    mem = snap["memory"]
    rdma = snap["rdma"]
    gw = snap.get("gateway") or {}

    status_badge = "[bold bright_green]● ONLINE[/]" if wg["online"] else "[bold red]● OFFLINE[/]"
    rt = wg.get("runtime") or {}
    ctx_len = int(wg.get("context_length") or 0)
    rt_parts = [rt.get("weight_format", ""), rt.get("kv_format", ""), f"{_fmt_ctx_short(ctx_len)} ctx" if ctx_len > 0 else ""]
    rt_str = escape(" · ".join(p for p in rt_parts if p))
    paused_badge = "  [bold black on yellow] PAUSED [/]" if (state and state.paused) else ""
    leases = int(gw.get("active_leases") or 0)
    gw_badge = f"  [dim]GW:{escape(str(gw.get('state', '?')))} L:{leases}[/]" if (gw.get("online") or gw.get("state")) else ""

    header = Text.from_markup(
        f"[bold bright_green]⚡ DGX SPARK TELEMETRY[/]   "
        f"[cyan]{escape(str(snap['host']))}[/]   {status_badge}   "
        f"[bold white]{escape(str(wg['model']))}[/] [dim]({rt_str})[/]{gw_badge}   "
        f"[dim]Up {fmt_uptime(wg['uptime_s'])} · {snap['timestamp']}[/]{paused_badge}"
    )

    items = [Panel(header, border_style="bright_green" if wg["online"] else "red")]

    if state is not None:
        bmsg, bkind = state.active_banner()
        if bmsg:
            bcol = {"ok": "bright_green", "warn": "yellow", "err": "red"}.get(bkind, "cyan")
            items.append(Panel(Text.from_markup(f"[bold {bcol}]{escape(bmsg)}[/]"), border_style=bcol))

    # Live IN-FLIGHT banner when a request is actively streaming
    live_req = next((r for r in (snap.get("recent") or []) if r.get("finish") == "streaming" or r.get("live_phase") not in (None, "", "done")), None)
    if live_req or wg.get("active_slots", 0) > 0:
        if live_req:
            phase = escape(str(live_req.get("live_phase") or "streaming").upper())
            tool_s = f" · tool=[bold magenta]{escape(str(live_req['live_tool']))}[/]" if live_req.get("live_tool") else ""
            snip = escape(str(live_req.get("live_snippet") or live_req.get("prompt_topic") or "")[: max(30, width - 58)])
            in_tok = int(live_req.get("prompt", 0))
            out_tok = int(live_req.get("gen", 0))
            live_ctx_tok = in_tok + out_tok
            ctx_tag = (
                f" · ctx=[bold cyan]{fmt_k(live_ctx_tok)}/{_fmt_ctx_short(ctx_len)}[/] ({live_ctx_tok / ctx_len * 100.0:.1f}%)"
                if (ctx_len > 0 and live_ctx_tok > 0)
                else ""
            )
            live_line = (
                f"[bold bright_cyan]▶ IN-FLIGHT [{phase}][/]{tool_s}  "
                f"[white]{escape(str(live_req.get('model', wg['model'])))}[/]  "
                f"in={in_tok:,} ({int(live_req.get('cached', 0)):,} cached) · "
                f"out=[bold bright_green]{out_tok:,}[/]{ctx_tag} · "
                f"[bold]{wg['live_tps']:.1f} t/s[/] · {float(live_req.get('total_s') or 0):.1f}s\n"
                f"[dim]{snip}[/]"
            )
        else:
            live_line = (
                f"[bold bright_cyan]▶ ACTIVE GENERATION[/]  "
                f"{wg['active_slots']}/{wg['max_slots']} slots · [bold bright_green]{wg['live_tps']:.1f} tok/s[/]"
            )
        items.append(Panel(Text.from_markup(live_line), border_style="bright_cyan"))

    # Column 1: Inference + Throughput sparkline + Context + KV bar
    tps_txt = f"[bold bright_green]{wg['decode_tps']:.2f} t/s[/]"
    if wg["live_tps"] > 0.5:
        tps_txt += f" [bold cyan](live {wg['live_tps']:.1f})[/]"
    pf_txt = f" · Pre {wg['prefill_tps']:.0f}/s" if wg.get("prefill_tps", 0) > 1 else ""
    tps_spark = ""
    if state and len(state.tps_hist) >= 2:
        pk = max(state.tps_hist)
        sp = _sparkline(state.tps_hist, width=18 if compact else 22, max_val=max(pk, 10.0), ascii_mode=ascii_mode)
        tps_spark = f"\nTrend:    [bright_green]{sp}[/] [dim]pk {pk:.1f}[/]"
    ctx_line = ""
    if ctx_len > 0:
        live_ctx_tok = (int(live_req.get("prompt") or 0) + int(live_req.get("gen") or 0)) if live_req else 0
        if live_ctx_tok > 0:
            ctx_pct = live_ctx_tok / ctx_len * 100.0
            ctx_line = f"\nContext:  [bold]{fmt_k(live_ctx_tok)}[/] / [bold cyan]{_fmt_ctx_short(ctx_len)}[/] ({ctx_pct:.1f}%)"
        else:
            ctx_line = f"\nContext:  [bold cyan]{_fmt_ctx_short(ctx_len)}[/] max"
    kv_bar = _bar(wg["kv_pct"], width=12 if compact else 15, ascii_mode=ascii_mode, warn=75.0, crit=90.0)
    col1 = (
        f"Decode:   {tps_txt} [dim](ITL {wg.get('itl_ms', 0):.0f}ms{pf_txt})[/]"
        f"{tps_spark}\n"
        f"TTFT:     P50 [cyan]{wg['ttft_p50_ms']:.0f}ms[/] · Avg {wg['ttft_avg_ms']:.0f}ms · Q {wg.get('queue_wait_ms', 0):.1f}ms\n"
        f"Slots:    [magenta]{wg['active_slots']}/{wg['max_slots']}[/] active · {wg['pending']} q · {wg['requests_total']} reqs ({wg.get('preemptions', 0)} pre)"
        f"{ctx_line}\n"
        f"KV Pool:  {kv_bar} {wg['kv_pct']:.1f}% ({fmt_k(wg['kv_tokens'])}/{fmt_k(wg['kv_cap'])})"
    )

    # Column 2: Speculation & Prefix Cache
    pos_rates = wg.get("spec_pos_rates") or []
    pos_str = " ".join(f"P{i+1}:{v:.0f}%" for i, v in enumerate(pos_rates)) if pos_rates else ""
    spec_lbl = (
        "MTP+Copy" if wg.get("engine") == "plusten"
        else "MTP" if wg.get("engine") == "vllm"
        else "DS41" if wg.get("engine") == "ds41fast"
        else "Eagle" if wg.get("engine") == "sglang"
        else "DSpark"
    )
    pref_bar = _bar(wg["prefix_hit_pct"], width=12 if compact else 15, ascii_mode=ascii_mode, warn=101.0, crit=101.0)
    extra_spec = ""
    if wg.get("engine") == "plusten" and rt.get("copy_rounds"):
        extra_spec = f" · copy={rt['copy_rounds']} ckpt={rt.get('prefix_ckpt_saved', '0')}"
    elif wg.get("engine") == "ds41fast" and rt.get("sam_accepted_total"):
        extra_spec = f" · SAM={rt['sam_accepted_total']} faults={rt.get('numerical_faults_total', '0')}"
    col2 = (
        f"{spec_lbl}: [bold cyan]{wg['spec_mean_a']:.2f} tok/step[/] ({wg['spec_accept_pct']:.1f}% accept){extra_spec}\n"
        + (f"Drafts:   [cyan]{pos_str}[/]\n" if pos_str else "")
        + f"Prefix:   {pref_bar} [bold green]{wg['prefix_hit_pct']:.1f}%[/] ({fmt_k(wg['prefix_hit_tokens'])}/{fmt_k(wg['prompt_tokens_total'])})\n"
        f"Output:   [bold]{fmt_k(wg['gen_tokens_total'])}[/] gen · {fmt_k(wg['prompt_tokens_total'])} prompt"
    )

    # Column 3: Dual-Spark GPU & Power
    cg = snap.get("cluster_gpu") or {}
    s1g, s2g = cg.get("s1") or {}, cg.get("s2") or {}
    has_s1 = ("util_pct" in s1g) or ("power_w" in s1g)
    has_s2 = ("util_pct" in s2g) or ("power_w" in s2g)
    if not has_s1 and not has_s2 and gpu.get("available"):
        s1g = gpu
        has_s1 = True
    if has_s1 or has_s2:
        gpu_lines = []
        if has_s1:
            s1_u = float(s1g.get("util_pct", 0.0))
            s1_t = float(s1g.get("temp_c", 0.0))
            s1_w = float(s1g.get("power_w", 0.0))
            s1_c = float(s1g.get("clock_mhz", 0.0))
            t1_col = "green" if s1_t < 70 else ("yellow" if s1_t < 82 else "red")
            s1_clk = f" · {s1_c:.0f}MHz" if s1_c > 0 else ""
            th1 = " [bold red]THROTTLED[/]" if cg.get("s1_throttled") else ""
            gpu_lines.append(f"Node 1:   [bold]{s1_u:3.0f}%[/] · [{t1_col}]{s1_t:.0f}°C[/] · {s1_w:.1f}W{s1_clk}{th1}")
        elif has_s2:
            gpu_lines.append("Node 1:   [dim]waiting for gateway s1_gpu[/]")
        if has_s2:
            t2 = float(s2g.get("temp_c", 0.0))
            t2_col = "green" if t2 < 70 else ("yellow" if t2 < 82 else "red")
            s2_clk = f" · {s2g['clock_mhz']:.0f}MHz" if s2g.get("clock_mhz") else ""
            th2 = " [bold red]THROTTLED[/]" if cg.get("s2_throttled") else ""
            gpu_lines.append(f"Node 2:   [bold]{s2g.get('util_pct', 0.0):3.0f}%[/] · [{t2_col}]{t2:.0f}°C[/] · {float(s2g.get('power_w', 0.0)):.1f}W{s2_clk}{th2}")
        cc = snap.get("cluster_cpu") or {}
        s1c, s2c = cc.get("s1") or {}, cc.get("s2") or {}
        has_c1 = bool(s1c.get("available") or ("util_pct" in s1c) or ("temp_c" in s1c))
        has_c2 = bool(s2c.get("available") or ("util_pct" in s2c) or ("temp_c" in s2c))
        if has_c1 or has_c2:
            def _fmt_cpu_c(tag: str, cd: dict) -> str:
                cu = float(cd.get("util_pct", 0.0))
                ct = float(cd.get("temp_c", 0.0))
                ccol = "green" if ct < 75 else ("yellow" if ct < 88 else "red")
                tp = f" [{ccol}]{ct:.0f}°C[/]" if ct > 0.5 else ""
                pfx = f"{tag} " if tag else ""
                return f"{pfx}[bold]{cu:2.0f}%[/]{tp}"
            if has_c1 and has_c2:
                gpu_lines.append(f"CPUs:     {_fmt_cpu_c('N1', s1c)} · {_fmt_cpu_c('N2', s2c)}")
            elif has_c1:
                gpu_lines.append(f"CPU (N1): {_fmt_cpu_c('', s1c)}")
            else:
                gpu_lines.append(f"CPU (N2): {_fmt_cpu_c('', s2c)}")
        tot_w = round(float(s1g.get("power_w", 0.0)) + float(s2g.get("power_w", 0.0)), 1)
        if tot_w <= 0.0:
            tot_w = float(cg.get("total_power_w", 0.0))
        partial_note = " [dim](N2 only)[/]" if (has_s2 and not has_s1) else ""
        gpu_lines.append(
            f"Cluster:  [bold yellow]{tot_w:.1f} W[/]{partial_note} · [cyan]{cg.get('tok_per_watt', 0):.2f} tok/W[/]"
        )
        if state:
            hist = state.s1_util_hist if has_s1 else state.s2_util_hist
            lbl = "N1" if has_s1 else "N2"
            if len(hist) >= 2:
                sp1 = _sparkline(hist, width=16 if compact else 20, max_val=100.0, ascii_mode=ascii_mode)
                gpu_lines.append(f"Util:     [cyan]{sp1}[/] [dim]{lbl} 0-100%[/]")
        col3 = "\n".join(gpu_lines)
    else:
        col3 = "GPU telemetry unavailable"

    # Column 4: Cluster Memory & Disk with visual bars
    dk = snap.get("disk") or {}
    cd = snap.get("cluster_disk") or {}
    s1d, s2d = cd.get("s1") or {}, cd.get("s2") or {}
    cm = snap.get("cluster_memory") or {}
    comb = cm.get("combined") or mem
    s1m, s2m = cm.get("s1"), cm.get("s2")
    bw = 10 if compact else 12
    if s1m and s2m:
        b1 = _bar(s1m.get("used_pct", 0.0), width=bw, ascii_mode=ascii_mode, warn=88.0, crit=95.0)
        b2 = _bar(s2m.get("used_pct", 0.0), width=bw, ascii_mode=ascii_mode, warn=88.0, crit=95.0)
        ram_block = (
            f"N1 RAM:   {b1} {s1m['used_gib']:.1f}G ([green]{s1m['avail_gib']:.1f}G free[/])\n"
            f"N2 RAM:   {b2} {s2m['used_gib']:.1f}G ([green]{s2m['avail_gib']:.1f}G free[/])\n"
            f"Total:    [bold]{comb.get('used_gib', 0):.1f}/{comb.get('total_gib', 0):.1f} GiB[/] · Swap {comb.get('swap_used_gib', 0):.1f}G\n"
        )
    else:
        bm = _bar(mem.get("used_pct", 0.0), width=bw, ascii_mode=ascii_mode, warn=88.0, crit=95.0)
        ram_block = (
            f"RAM:      {bm} {mem.get('used_gib', 0):.1f}/{mem.get('total_gib', 0):.1f} GiB ([green]{mem.get('avail_gib', 0):.1f}G free[/])\n"
            f"Swap:     {comb.get('swap_used_gib', 0):.1f}/{comb.get('swap_total_gib', 0):.1f} GiB ({comb.get('swap_pct', 0):.0f}%)\n"
        )
    if s1d and s2d:
        nvme_block = (
            f"N1 NVMe:  [bold]{s1d.get('free_tb', 0):.2f} TB[/] free ({s1d.get('used_pct', 0):.0f}% used)\n"
            f"N2 NVMe:  [bold]{s2d.get('free_tb', 0):.2f} TB[/] free ({s2d.get('used_pct', 0):.0f}% used)"
        )
    else:
        one_d = s1d or s2d or dk
        nvme_block = f"NVMe:     [bold]{one_d.get('free_tb', 0):.2f} TB[/] free ({one_d.get('used_pct', 0):.0f}% used)"
    col4 = f"{ram_block}{nvme_block}"

    if compact:
        kpi_top = Table(expand=True, box=None, padding=(0, 1))
        kpi_top.add_column("Inference & KV", ratio=1)
        kpi_top.add_column("Speculation & Cache", ratio=1)
        kpi_top.add_row(col1, col2)

        kpi_bot = Table(expand=True, box=None, padding=(0, 1))
        kpi_bot.add_column("GPU, CPU & Power", ratio=1)
        kpi_bot.add_column("Unified RAM & NVMe", ratio=1)
        kpi_bot.add_row(col3, col4)

        items.append(Panel(Group(kpi_top, Text(""), kpi_bot), title="[bold]Cluster Overview (Compact)[/]", border_style="cyan"))
    else:
        kpi = Table(expand=True, box=None, padding=(0, 1))
        kpi.add_column("Inference & KV", ratio=1)
        kpi.add_column("Speculation & Cache", ratio=1)
        kpi.add_column("GPU, CPU & Power", ratio=1)
        kpi.add_column("Unified RAM & NVMe", ratio=1)
        kpi.add_row(col1, col2, col3, col4)
        items.append(Panel(kpi, title="[bold]Cluster Overview[/]", border_style="cyan"))

    # RDMA + Services row
    net = Table(expand=True, show_header=True, header_style="bold cyan", box=None)
    net.add_column("RDMA Rail")
    net.add_column("State", width=7)
    net.add_column("Link", width=11)
    net.add_column("RX MB/s", justify="right", width=9)
    net.add_column("TX MB/s", justify="right", width=9)
    net.add_column("Err", justify="right", width=5)
    for r in rdma:
        st_s = "[green]ACTIVE[/]" if r["active"] else "[red]DOWN[/]"
        err_s = "[green]0[/]" if r["errors"] == 0 else f"[red]{r['errors']}[/]"
        net.add_row(r["dev"], st_s, r["rate"], f"{r['rx_mbs']:.1f}", f"{r['tx_mbs']:.1f}", err_s)

    rdma_trend = ""
    if state and len(state.rdma_hist) >= 2 and rdma:
        rpk = max(state.rdma_hist)
        rsp = _sparkline(state.rdma_hist, width=22 if compact else 32, max_val=max(rpk, 50.0), ascii_mode=ascii_mode)
        rdma_trend = f"  [cyan]Fabric:[/] [bright_cyan]{rsp}[/] [dim]now {state.rdma_hist[-1]:.1f} · pk {rpk:.1f} MB/s[/]"

    svc_pills = []
    for name, st in snap["services"].items():
        if st == "active":
            svc_pills.append(f"[green]● {escape(str(name))}[/]")
        elif st in ("inactive", "failed"):
            svc_pills.append(f"[dim]○ {escape(str(name))}[/]")
    svc_line = Text.from_markup(("  ".join(svc_pills) or "[dim]No tracked local units[/]") + rdma_trend)
    env_txt, env_drift = _format_env_oneliner(snap.get("env"), snap.get("cluster_memory"))
    if env_txt:
        drift_badge = f"  [bold yellow]⚠ {env_drift} DRIFT[/]" if env_drift > 0 else ""
        stack_line = Text.from_markup(f"[bold cyan]Stack:[/] [dim]{escape(env_txt)}[/]{drift_badge}")
        panel_body = Group(net, svc_line, stack_line) if rdma else Group(svc_line, stack_line)
    else:
        panel_body = Group(net, svc_line) if rdma else svc_line
    items.append(Panel(panel_body, title="[bold]RDMA Fabric & Services[/]", border_style="blue"))

    # Recent Requests table with height-aware row cap so bottom key legend never clips off-screen
    recent = snap.get("recent") or []
    overhead = (29 if compact else 24) + (4 if (live_req or wg.get("active_slots", 0) > 0) else 0)
    max_req_rows = max(2, min(8, height - overhead)) if state is not None else 8
    visible_recent = recent[:max_req_rows]
    if visible_recent:
        if state is not None and state.req_idx >= len(visible_recent):
            state.req_idx = max(0, len(visible_recent) - 1)
        rtab = Table(expand=True, show_header=True, header_style="bold magenta")
        if state is not None:
            rtab.add_column("", width=2)
        rtab.add_column("Time", width=8)
        if not compact:
            rtab.add_column("Model", max_width=24, no_wrap=True)
        rtab.add_column("Prompt (Cached)", justify="right")
        rtab.add_column("Gen", justify="right", width=6)
        rtab.add_column("TTFT", justify="right", width=7)
        rtab.add_column("tok/s", justify="right", width=7)
        rtab.add_column("Finish", width=10)
        if not compact:
            rtab.add_column("Preview", ratio=1, no_wrap=True)
        for i, r in enumerate(visible_recent):
            sel = state is not None and i == state.req_idx
            tps_s = f"[bold bright_green]{r['tps']:.1f}[/]" if r["tps"] >= 25 else f"{r['tps']:.1f}"
            prompt_s = escape(str(r.get("prompt_label") or f"{r['prompt']:,} ({r['cached']:,})"))
            ttft_s = escape(str(r.get("ttft_label") or (f"{r['ttft_ms']/1000:.2f}s" if r["ttft_ms"] >= 1000 else f"{r['ttft_ms']:.0f}ms")))
            fin = str(r.get("finish") or "")
            fin_e = escape(fin)
            fin_s = (
                f"[bold bright_cyan]{fin_e}[/]" if fin == "streaming"
                else f"[magenta]{fin_e}[/]" if "tool" in fin
                else f"[yellow]{fin_e}[/]" if fin in ("error", "cancelled", "length")
                else f"[green]{fin_e}[/]"
            )
            row = []
            if state is not None:
                row.append("[bold magenta]▸[/]" if sel else " ")
            row.append(f"[bold]{escape(str(r['time']))}[/]" if sel else escape(str(r["time"])))
            if not compact:
                mdl = escape(str(r.get("model") or wg["model"])[:24])
                row.append(f"[bold white]{mdl}[/]" if sel else f"[dim]{mdl}[/]")
            row.extend([prompt_s, f"{r['gen']:,}", ttft_s, tps_s, fin_s])
            if not compact:
                snip = escape(str(r.get("prompt_topic") or r.get("prompt_preview") or "").replace("\n", " ")[:48])
                row.append(f"[white]{snip}[/]" if sel else f"[dim]{snip}[/]")
            rtab.add_row(*row)
        items.append(Panel(rtab, title="[bold]Recent Inference Requests (↑/↓ + Enter to Inspect)[/]", border_style="magenta"))

    cmode = "Full" if compact else "Compact"
    paused = bool(state.paused) if state is not None else False
    pdf_busy = bool(state.pdf_busy) if state is not None else False
    items.append(_build_key_legend([
        ("↑/↓", "Select Req", "cyan"),
        ("Enter", "Inspect Prompt", "cyan"),
        ("m", "Switch Model", "yellow"),
        ("e", "CUDA/Stack", "bright_cyan"),
        ("s", "Saving…" if pdf_busy else "Save PDF", "yellow" if pdf_busy else "green"),
        ("c", f"{cmode} View", "cyan"),
        ("p", "Resume" if paused else "Pause", "yellow" if paused else "cyan"),
        ("r", "Refresh", "cyan"),
        ("q", "Quit", "red"),
    ], prefix="Keys" if state is not None else "Live TUI Keys"))

    return Group(*items)


def _read_key_nonblock(fd: int, timeout: float) -> str | None:
    """Read a single keypress or ANSI arrow/escape sequence without blocking."""
    r, _, _ = select.select([fd], [], [], max(0.0, timeout))
    if not r:
        return None
    b = os.read(fd, 1)
    if not b:
        return None
    if b == b"\x1b":
        r2, _, _ = select.select([fd], [], [], 0.03)
        if not r2:
            return "ESC"
        b2 = os.read(fd, 1)
        if b2 == b"[":
            r3, _, _ = select.select([fd], [], [], 0.03)
            if r3:
                b3 = os.read(fd, 1)
                if b3 == b"A":
                    return "UP"
                if b3 == b"B":
                    return "DOWN"
        return "ESC"
    if b in (b"\r", b"\n"):
        return "ENTER"
    if b == b"\x03":
        return "CTRL_C"
    return b.decode("utf-8", errors="ignore")


def run_cli(collector: TelemetryCollector, once: bool, interval: float, compact: bool = True, ascii_mode: bool = False, env_only: bool = False):
    try:
        from rich.console import Console
        from rich.live import Live
    except ImportError:
        print(
            "NOTE: python3-rich is not installed; printing JSON snapshot instead.\n"
            "Install Rich for the interactive SSH TUI: sudo apt-get install -y python3-rich",
            file=sys.stderr,
        )
        snap = collector.sample()
        print(json.dumps(snap.get("env") if env_only else snap, indent=2))
        return

    console = Console()
    if env_only:
        snap = collector.sample()
        console.print(_build_env_view(snap, state=None, width=console.size.width))
        return

    if once:
        collector.sample()
        time.sleep(0.5)
        snap = collector.sample()
        st = TuiState(compact=compact, ascii_mode=ascii_mode)
        st.record(snap)
        console.print(build_rich_view(snap, state=None, width=console.size.width, height=console.size.height, compact_default=compact))
        return

    state = TuiState(compact=compact, ascii_mode=ascii_mode)
    snap = collector.sample()
    state.record(snap)

    interactive = sys.stdin.isatty()
    old_tty = None
    fd = sys.stdin.fileno() if interactive else -1
    if interactive:
        try:
            import termios
            import tty
            old_tty = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception:
            interactive = False
            old_tty = None

    last_sample = time.monotonic()
    try:
        with Live(build_rich_view(snap, state=state, width=console.size.width, height=console.size.height), console=console, refresh_per_second=6, screen=True) as live:
            while True:
                now = time.monotonic()
                wait_s = min(0.15, max(0.02, interval - (now - last_sample)))
                key = _read_key_nonblock(fd, wait_s) if interactive else None
                if not interactive:
                    time.sleep(wait_s)

                need_render = False
                force_sample = False

                if key in ("q", "Q", "CTRL_C"):
                    break
                elif key is not None:
                    need_render = True
                    if state.mode == "main":
                        if key in ("UP", "k"):
                            state.req_idx = max(0, state.req_idx - 1)
                        elif key in ("DOWN", "j"):
                            lim = max(0, min(8, len(snap.get("recent") or [])) - 1)
                            state.req_idx = min(lim, state.req_idx + 1)
                        elif key in ("ENTER", "i"):
                            state.open_inspector(snap.get("recent") or [])
                        elif key in ("m", "M"):
                            state.refresh_switch_catalog()
                            state.mode = "switch"
                        elif key in ("e", "E", "v", "V"):
                            state.refresh_env(collector=collector, force=False)
                            state.mode = "env"
                        elif key in ("s", "S"):
                            state.trigger_pdf_export(snap)
                        elif key in ("c", "C"):
                            cur_c = state.compact_override if state.compact_override is not None else (console.size.width < 114)
                            state.compact_override = not cur_c
                        elif key in ("p", "P"):
                            state.paused = not state.paused
                        elif key in ("r", "R"):
                            force_sample = True
                    elif state.mode == "inspect":
                        if key in ("UP", "k"):
                            state.inspect_scroll = max(0, state.inspect_scroll - 2)
                        elif key in ("DOWN", "j"):
                            state.inspect_scroll += 2
                        elif key in ("r", "R"):
                            state.open_inspector(snap.get("recent") or [])
                        elif key in ("ESC", "b", "B", "ENTER"):
                            state.mode = "main"
                    elif state.mode == "switch":
                        if key in ("UP", "k"):
                            state.switch_idx = max(0, state.switch_idx - 1)
                        elif key in ("DOWN", "j"):
                            state.switch_idx = min(max(0, len(state.switch_models) - 1), state.switch_idx + 1)
                        elif key == "ENTER" and state.switch_models:
                            chosen = state.switch_models[state.switch_idx]["id"]
                            state.trigger_switch(chosen)
                        elif key in ("u", "U"):
                            state.trigger_unload()
                        elif key in ("r", "R"):
                            state.refresh_switch_catalog()
                        elif key in ("ESC", "m", "M", "b", "B"):
                            state.mode = "main"
                    elif state.mode == "env":
                        if key in ("s", "S"):
                            state.trigger_pdf_export(snap)
                        elif key in ("r", "R"):
                            state.refresh_env(collector=collector, force=True)
                        elif key in ("ESC", "e", "E", "v", "V", "b", "B"):
                            state.mode = "main"

                now = time.monotonic()
                if force_sample or (not state.paused and (now - last_sample) >= interval):
                    snap = collector.sample()
                    state.record(snap)
                    if state.mode == "switch":
                        state.refresh_switch_catalog()
                    last_sample = now
                    need_render = True
                if state.consume_dirty() or state.pdf_busy or state.switch_busy:
                    need_render = True

                if need_render:
                    live.update(build_rich_view(snap, state=state, width=console.size.width, height=console.size.height))
    except KeyboardInterrupt:
        pass
    finally:
        if old_tty is not None:
            try:
                import termios
                termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
            except Exception:
                pass


# ============================================================================
# GUI MODE (PyQt5 — Dark Obsidian Glass Theme + Smooth Anti-Aliased Graphs)
# ============================================================================
def _build_gui_components():
    try:
        from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal, QPoint, QPointF, QRect, QRectF
        from PyQt5.QtGui import (
            QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient,
        )
        from PyQt5.QtPrintSupport import QPrinter
        from PyQt5.QtWidgets import (
            QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
            QHBoxLayout, QHeaderView, QLabel, QMainWindow, QPlainTextEdit, QProgressBar,
            QPushButton, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
        )
    except ImportError as e:
        raise ImportError(f"PyQt5 is required for --gui and PDF export ({e}).") from e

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
                fm_foot = painter.fontMetrics()
                foot_rect = QRect(margin_x, ph - footer_h + pt(3), content_w, footer_h - pt(4))
                right_txt = f"Page {page_num}" + (f"  ·  {extra_right}" if extra_right else "")
                right_w = fm_foot.horizontalAdvance(right_txt)
                left_max_w = max(pt(80), content_w - right_w - pt(16))
                left_txt = fm_foot.elidedText(footer_text, Qt.ElideRight, left_max_w)
                painter.drawText(QRect(margin_x, foot_rect.y(), left_max_w, foot_rect.height()), Qt.AlignLeft | Qt.AlignVCenter, left_txt)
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
                title_w = min(int(content_w * 0.50), painter.fontMetrics().horizontalAdvance(hdr_txt) + pt(12))
                painter.drawText(QRect(margin_x + pt(9), top_y - pt(1), title_w, pt(18)), Qt.AlignLeft | Qt.AlignVCenter, hdr_txt)

                painter.setFont(f_sub)
                painter.setPen(QColor("#94a3b8"))
                meta_raw = f"{len(rows_list)} request(s)" + (f"  ·  {header_meta}" if header_meta else "")
                meta_x = margin_x + pt(9) + title_w + pt(12)
                meta_w = max(pt(80), (margin_x + content_w) - meta_x)
                meta_txt = painter.fontMetrics().elidedText(meta_raw, Qt.ElideRight, meta_w)
                painter.drawText(QRect(meta_x, top_y, meta_w, pt(16)), Qt.AlignRight | Qt.AlignVCenter, meta_txt)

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
                _gateway_url() + path,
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
        s1g = cg.get("s1") or {}
        s2g = cg.get("s2") or {}
        if not s1g and not s2g and gpu.get("available"):
            s1g = gpu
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
            ctx_len = int(wg.get("context_length") or 0)
            reqs = int(wg.get("requests_total") or 0)
            preempt = int(wg.get("preemptions") or 0)
            ctx_note = f" Max context window: {_fmt_ctx_short(ctx_len)} tokens." if ctx_len > 0 else ""
            live_s = (
                f"{act} of {mx} concurrent slot(s) busy right now.{ctx_note} Short-term KV scratchpad is {kv_pct:.1f}% full "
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
            tot_w = float(cg.get("total_power_w") or 0.0)
            if tot_w <= 0.0:
                tot_w = round(float(s1g.get("power_w") or 0.0) + float(s2g.get("power_w") or 0.0), 1)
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
            node_parts = []
            if "util_pct" in s1g or "power_w" in s1g:
                node_parts.append(f"Node 1 GPU: {s1_clk:.0f} MHz at {s1_t:.0f}°C ({s1_u:.0f}%)")
            if "util_pct" in s2g or "power_w" in s2g:
                node_parts.append(f"Node 2 GPU: {s2_clk:.0f} MHz at {s2_t:.0f}°C ({s2_u:.0f}%)")
            cc = snap.get("cluster_cpu") or {}
            s1c, s2c = cc.get("s1") or {}, cc.get("s2") or {}
            if s1c.get("available") or s1c.get("temp_c", 0) > 0:
                node_parts.append(f"N1 CPU: {float(s1c.get('util_pct', 0)):.0f}% at {float(s1c.get('temp_c', 0)):.0f}°C")
            if s2c.get("available") or s2c.get("temp_c", 0) > 0:
                node_parts.append(f"N2 CPU: {float(s2c.get('util_pct', 0)):.0f}% at {float(s2c.get('temp_c', 0)):.0f}°C")
            nodes_s = (" · ".join(node_parts) + ". ") if node_parts else ""
            live_s = (
                f"Drawing {tot_w:.1f}W combined ({tpw:.2f} tok/W). "
                f"{nodes_s}{status_note}"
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
            cc = snap.get("cluster_cpu") or {}
            s1c, s2c = cc.get("s1") or {}, cc.get("s2") or {}
            c1_u, c1_t = float(s1c.get("util_pct") or 0.0), float(s1c.get("temp_c") or 0.0)
            c2_u, c2_t = float(s2c.get("util_pct") or 0.0), float(s2c.get("temp_c") or 0.0)
            diff = abs(s1_u - s2_u)
            bal = "Perfectly balanced across both GPUs." if diff <= 10 else f"Split load ({diff:.0f}% gap — normal for 1-node models)."
            cpu_live = f" CPUs: N1 {c1_u:.0f}% {c1_t:.0f}°C / N2 {c2_u:.0f}% {c2_t:.0f}°C." if (c1_t > 0 or c2_t > 0) else ""
            return {
                "title": "Dual-Node GPU / CPU & Thermals Graph",
                "tagline": "Overlays GPU (solid) & CPU (dashed) load and temps on one 0–100 scale",
                "accent": "#22c55e",
                "intro": "Plots GPU workload (%) and chip temperature (°C) as solid lines alongside CPU utilization (%) and peak die temperature (°C) as dashed lines for both Node 1 and Node 2. Use the All / GPU / CPU pill in the top-right corner to filter.",
                "live": f"GPUs: N1 {s1_u:.0f}% {s1_t:.0f}°C / N2 {s2_u:.0f}% {s2_t:.0f}°C ({bal}){cpu_live}",
                "items": [
                    ("G1% / G2% & G1°C / G2°C (solid)", "GPU utilization (green/cyan) and GPU temps (amber/rose) on Node 1 & Node 2."),
                    ("C1% / C2% & C1°C / C2°C (dashed)", "CPU utilization (lime/sky) and peak CPU die temp (purple/pink) read directly from kernel procfs/sysfs."),
                    ("All / GPU / CPU button", "Click to toggle between combined overlay, GPU-only, or CPU-only curves."),
                ],
                "healthy": "GPUs near 90–100% and <82°C during decode; CPU die temps under 90°C during heavy tool/offload bursts.",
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
            env_s, _ = _format_env_oneliner(snap.get("env"), snap.get("cluster_memory"))
            env_live = f" · {env_s}" if env_s else ""
            return {
                "title": "RoCE, Node Health & Services",
                "tagline": "Hardware vitals, CUDA/driver stack, network error counter & SSD space",
                "accent": "#38bdf8",
                "intro": "Your bottom-left hardware checklist: verifies both DAC cable rails have zero packet errors, compares Node 1 vs Node 2 vitals, shows live Driver/CUDA/Engine versions, and checks every background service.",
                "live": f"{up_cnt}/{tot_cnt} tracked services running · RDMA hardware errors: {errs}{env_live}.",
                "items": [
                    ("rocep1s0f0 / roceP2p1s0f0", "Your two 100G RDMA rails (RX = receive, TX = transmit, err=0 means clean cable)."),
                    ("Node 1 / Node 2 lines", "Side-by-side memory, free headroom, GPU load, temperature, and wattage per node."),
                    ("Stack (Driver / CUDA)", "Driver max CUDA vs. host CUDA toolkit vs. active model container CUDA. Click the Stack line or top-bar Stack button to compare Node 1 vs. Node 2 and all model runtimes."),
                    ("Green / gray dots", "Live status of Open WebUI, Caddy HTTPS proxy, spark-gateway, Codex tunnel, and active model container."),
                    ("NVMe Storage", "Free SSD space for downloading/storing additional local AI models."),
                ],
                "healthy": "err=0 on both RDMA rails, N1↔N2 versions in sync (0 drift), and green dots on active services.",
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
                     show_peak: bool = True, info_badge: InfoBadge | None = None,
                     dashed_indices: set[int] | None = None, mode_button: QPushButton | None = None):
            super().__init__()
            self.title = title
            self.unit = unit
            self.series_spec = series_spec
            self.fixed_max = fixed_max
            self.history = history
            self.window = window
            self.show_peak = show_peak
            self.info_badge = info_badge
            self.dashed_indices: set[int] = set(dashed_indices or ())
            self.visible_indices: set[int] | None = None
            self.mode_button = mode_button
            self.data: list[deque[float]] = [deque(maxlen=history) for _ in series_spec]
            self.setMinimumHeight(180)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.setObjectName("GraphCard")
            if self.mode_button is not None:
                self.mode_button.setParent(self)
                self.mode_button.show()
            if self.info_badge is not None:
                self.info_badge.setParent(self)
                self.info_badge.show()

        def resizeEvent(self, event):
            super().resizeEvent(event)
            rx = self.width() - 8
            if self.info_badge is not None:
                rx -= self.info_badge.width()
                self.info_badge.move(rx, 8)
                rx -= 6
            if self.mode_button is not None:
                rx -= self.mode_button.width()
                self.mode_button.move(rx, 8)

        def set_visible_indices(self, indices: set[int] | None):
            self.visible_indices = set(indices) if indices is not None else None
            self.update()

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

            vis = [list(d)[-self.window:] for d in self.data]
            active_idx = [
                i for i in range(len(self.series_spec))
                if (self.visible_indices is None or i in self.visible_indices)
            ]

            # Header inside card
            p.setPen(QColor("#e2e8f0"))
            p.setFont(QFont("Sans Serif", 10, QFont.Bold))
            p.drawText(14, 23, self.title)

            right_pad = 14
            if self.info_badge is not None:
                right_pad += self.info_badge.width() + 8
            if self.mode_button is not None:
                right_pad += self.mode_button.width() + 8

            two_row_legend = len(active_idx) > 4
            p.setFont(QFont("Monospace", 8, QFont.Bold))
            if two_row_legend:
                row1_idx = [i for i in active_idx if i not in self.dashed_indices]
                row2_idx = [i for i in active_idx if i in self.dashed_indices]
                for row_y, prefix, idxs in ((37, "GPU:", row1_idx), (49, "CPU:", row2_idx)):
                    lx = 14
                    p.setPen(QColor("#64748b"))
                    p.drawText(lx, row_y, prefix)
                    lx += p.fontMetrics().horizontalAdvance(prefix) + 8
                    for idx in idxs:
                        name, col_hex = self.series_spec[idx]
                        val = vis[idx][-1] if vis[idx] else 0.0
                        dash_tag = "--" if idx in self.dashed_indices else ""
                        label = f"{dash_tag}{name}:{val:.0f}{self.unit}"
                        p.setPen(QColor(col_hex))
                        p.drawText(lx, row_y, label)
                        lx += p.fontMetrics().horizontalAdvance(label) + 10
                top = 58
            else:
                rx = w - right_pad
                if self.show_peak and active_idx and vis[active_idx[0]]:
                    pk = max(vis[active_idx[0]])
                    pk_lbl = f"Peak {pk:.1f}{self.unit}"
                    tw = p.fontMetrics().horizontalAdvance(pk_lbl)
                    rx -= tw
                    p.setPen(QColor("#64748b"))
                    p.drawText(rx, 23, pk_lbl)
                    rx -= 14

                for idx in reversed(active_idx):
                    name, col_hex = self.series_spec[idx]
                    val = vis[idx][-1] if vis[idx] else 0.0
                    label = f"{name}: {val:.1f}{self.unit}"
                    tw = p.fontMetrics().horizontalAdvance(label)
                    rx -= tw
                    p.setPen(QColor(col_hex))
                    p.drawText(rx, 23, label)
                    rx -= 12
                top = 38

            left, right, bottom = 46, w - 14, h - 18
            pw, ph = max(10, right - left), max(10, bottom - top)

            obs_max = max((max(vis[i]) for i in active_idx if vis[i]), default=1.0)
            if self.fixed_max is not None:
                ymax = self.fixed_max if obs_max <= self.fixed_max else obs_max * 1.05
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

            for draw_pos, idx in enumerate(active_idx):
                _, col_hex = self.series_spec[idx]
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

                c = QColor(col_hex)
                is_dashed = idx in self.dashed_indices
                if draw_pos < 2 and not is_dashed:
                    fill_path = QPainterPath(line_path)
                    fill_path.lineTo(coords[-1].x(), bottom)
                    fill_path.lineTo(coords[0].x(), bottom)
                    fill_path.closeSubpath()
                    grad = QLinearGradient(0, top, 0, bottom)
                    alpha_top = 68 if len(active_idx) <= 2 else 32
                    grad.setColorAt(0.0, QColor(c.red(), c.green(), c.blue(), alpha_top))
                    grad.setColorAt(1.0, QColor(c.red(), c.green(), c.blue(), 3))
                    p.fillPath(fill_path, grad)

                pen = QPen(c, 1.6 if is_dashed else (2.1 if draw_pos < 2 else 1.7))
                if is_dashed:
                    pen.setStyle(Qt.DashLine)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setBrush(Qt.NoBrush)
                p.setPen(pen)
                p.drawPath(line_path)

                last = coords[-1]
                p.setBrush(c)
                p.setPen(Qt.NoPen)
                p.drawEllipse(last, 2.8 if is_dashed else 3.4, 2.8 if is_dashed else 3.4)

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
                req = urllib.request.Request(f"{_gateway_url()}/spark/trace/{rid}", headers=hdrs)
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

    class EnvRefreshWorker(QThread):
        fetched = pyqtSignal(dict)

        def __init__(self, col: TelemetryCollector, force: bool = True):
            super().__init__()
            self._col = col
            self._force = force

        def run(self):
            try:
                data = self._col._fetch_env(force=self._force)
            except Exception:
                data = {}
            self.fetched.emit(data if isinstance(data, dict) else {})

    class StackEnvDialog(QDialog):
        """3-tab dark obsidian inspector for Driver, CUDA, Node 1 vs Node 2 sync, and per-model package versions."""

        def __init__(self, env_data: dict, col: TelemetryCollector, parent=None):
            super().__init__(parent)
            self._col = col
            self._env: dict = dict(env_data or {})
            self._refresh_worker: EnvRefreshWorker | None = None
            self.setWindowTitle("Cluster Stack, CUDA & Model Runtime Versions")
            self.resize(980, 660)
            self.setStyleSheet("""
                QDialog, QWidget { background: #0a0e14; color: #e2e8f0; font-family: 'Ubuntu', 'Sans Serif'; }
                QFrame#Tile { background: #111822; border: 1px solid #1e293b; border-radius: 8px; }
                QFrame#RuntimeCard { background: #111822; border: 1px solid #1e293b; border-radius: 9px; }
                QFrame#RuntimeCardActive { background: #101c16; border: 1px solid #22543d; border-left: 4px solid #76b900; border-radius: 9px; }
                QTabWidget::pane { border: 1px solid #1e293b; border-radius: 8px; background: #0d131c; }
                QTabBar::tab {
                    background: #141c28; color: #94a3b8; border: 1px solid #1e293b;
                    padding: 6px 14px; border-top-left-radius: 6px; border-top-right-radius: 6px;
                    font-weight: 700; font-size: 11px; margin-right: 3px;
                }
                QTabBar::tab:selected { background: #1a2638; color: #38bdf8; border-bottom-color: #0d131c; }
                QPlainTextEdit {
                    background: #0b1018; color: #e2e8f0; border: 1px solid #1e293b;
                    border-radius: 6px; font-family: monospace; font-size: 11px; padding: 8px;
                }
                QTableWidget {
                    background: #0d131c; alternate-background-color: #121a26;
                    border: none; gridline-color: #1e293b; font-family: monospace; font-size: 11px;
                }
                QHeaderView::section {
                    background: #162030; color: #94a3b8; border: none;
                    border-bottom: 1px solid #263448; padding: 5px 8px; font-size: 11px; font-weight: 700;
                }
                QScrollArea { border: none; background: transparent; }
                QPushButton {
                    background: #172030; color: #e2e8f0; border: 1px solid #2b3b52;
                    border-radius: 6px; padding: 5px 12px; font-weight: 600; font-size: 11px;
                }
                QPushButton:hover { border-color: #76b900; }
            """)

            lay = QVBoxLayout(self)
            lay.setContentsMargins(14, 12, 14, 12)
            lay.setSpacing(9)

            top = QHBoxLayout()
            top.setSpacing(8)
            title = QLabel("⚙ CLUSTER STACK, CUDA & MODEL RUNTIMES")
            title.setStyleSheet("color: #38bdf8; font-size: 14px; font-weight: 800; letter-spacing: 0.6px;")
            self.lbl_sync = QLabel("● CHECKING")
            self.lbl_sync.setStyleSheet("background: #1e293b; color: #94a3b8; border-radius: 6px; padding: 3px 9px; font-weight: 700; font-size: 11px;")
            self.btn_refresh = QPushButton("Refresh")
            self.btn_refresh.clicked.connect(self._on_refresh)
            top.addWidget(title)
            top.addWidget(self.lbl_sync)
            top.addStretch(1)
            top.addWidget(self.btn_refresh)
            lay.addLayout(top)

            self.lbl_summary_pills = QLabel("—")
            self.lbl_summary_pills.setWordWrap(True)
            self.lbl_summary_pills.setStyleSheet(
                "background: #111822; border: 1px solid #1e293b; border-radius: 8px; "
                "padding: 7px 11px; font-family: monospace; font-size: 11px; color: #cbd5e1;"
            )
            lay.addWidget(self.lbl_summary_pills)

            self.lbl_alerts = QLabel("")
            self.lbl_alerts.setWordWrap(True)
            self.lbl_alerts.setVisible(False)
            lay.addWidget(self.lbl_alerts)

            self.tabs = QTabWidget()

            self.rt_scroll = QScrollArea()
            self.rt_scroll.setWidgetResizable(True)
            self.rt_container = QWidget()
            self.rt_layout = QVBoxLayout(self.rt_container)
            self.rt_layout.setContentsMargins(10, 10, 10, 10)
            self.rt_layout.setSpacing(10)
            self.rt_scroll.setWidget(self.rt_container)
            self.tabs.addTab(self.rt_scroll, "Model Runtimes && Packages")

            t_nodes = QWidget()
            tn_lay = QVBoxLayout(t_nodes)
            tn_lay.setContentsMargins(10, 10, 10, 10)
            self.tbl_nodes = QTableWidget(0, 4)
            self.tbl_nodes.setHorizontalHeaderLabels(["Component", "Node 1", "Node 2", "Sync"])
            self.tbl_nodes.setAlternatingRowColors(True)
            self.tbl_nodes.verticalHeader().setVisible(False)
            self.tbl_nodes.verticalHeader().setDefaultSectionSize(25)
            self.tbl_nodes.setEditTriggers(QTableWidget.NoEditTriggers)
            nhdr = self.tbl_nodes.horizontalHeader()
            nhdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
            nhdr.setSectionResizeMode(1, QHeaderView.Stretch)
            nhdr.setSectionResizeMode(2, QHeaderView.Stretch)
            nhdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
            tn_lay.addWidget(self.tbl_nodes)
            self.tabs.addTab(t_nodes, "Cluster Nodes (N1 vs N2)")

            t_raw = QWidget()
            tr_lay = QVBoxLayout(t_raw)
            tr_lay.setContentsMargins(10, 10, 10, 10)
            self.txt_raw = QPlainTextEdit()
            self.txt_raw.setReadOnly(True)
            tr_lay.addWidget(self.txt_raw)
            self.tabs.addTab(t_raw, "Raw Env JSON")

            lay.addWidget(self.tabs, stretch=1)

            foot = QHBoxLayout()
            self.lbl_meta = QLabel("")
            self.lbl_meta.setStyleSheet("color: #64748b; font-size: 11px;")
            btn_copy = QPushButton("Copy JSON")
            btn_copy.clicked.connect(self._copy_json)
            btn_close = QPushButton("Close")
            btn_close.clicked.connect(self.accept)
            foot.addWidget(self.lbl_meta)
            foot.addStretch(1)
            foot.addWidget(btn_copy)
            foot.addWidget(btn_close)
            lay.addLayout(foot)

            self._populate(self._env)

        def _on_refresh(self):
            self.btn_refresh.setEnabled(False)
            self.btn_refresh.setText("Refreshing…")
            self._refresh_worker = EnvRefreshWorker(self._col, force=True)
            self._refresh_worker.fetched.connect(self._on_refreshed)
            self._refresh_worker.start()

        def _on_refreshed(self, data: dict):
            self.btn_refresh.setEnabled(True)
            self.btn_refresh.setText("Refresh")
            if data:
                self._env = data
                self._populate(data)

        def _copy_json(self):
            QApplication.clipboard().setText(self.txt_raw.toPlainText())
            self.lbl_meta.setText("Copied stack JSON to clipboard!")

        def _clear_layout(self, layout):
            while layout.count():
                item = layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()

        def _populate(self, env: dict):
            nodes = env.get("nodes") or {}
            s1 = nodes.get("s1") or {}
            s2 = nodes.get("s2") or {}
            runtimes = env.get("runtimes") or []
            drift = env.get("drift") or []
            notes = env.get("notes") or []
            summ = env.get("summary") or {}

            if drift:
                self.lbl_sync.setText(f"⚠ {len(drift)} DRIFT")
                self.lbl_sync.setStyleSheet("background: #33270d; color: #fbbf24; border-radius: 6px; padding: 3px 9px; font-weight: 800; font-size: 11px;")
            elif s2:
                self.lbl_sync.setText("● N1↔N2 IN SYNC")
                self.lbl_sync.setStyleSheet("background: #14331a; color: #76b900; border-radius: 6px; padding: 3px 9px; font-weight: 800; font-size: 11px;")
            else:
                self.lbl_sync.setText("● SINGLE NODE")
                self.lbl_sync.setStyleSheet("background: #102a43; color: #38bdf8; border-radius: 6px; padding: 3px 9px; font-weight: 700; font-size: 11px;")

            pills = [
                f"<span style='color:#76b900;'><b>Driver:</b></span> {summ.get('driver') or s1.get('driver') or '—'}",
                f"<span style='color:#00d4ff;'><b>Driver CUDA:</b></span> {summ.get('driver_cuda') or s1.get('driver_cuda') or '—'}",
                f"<span style='color:#38bdf8;'><b>Host CUDA:</b></span> {summ.get('host_cuda') or s1.get('host_cuda') or '—'} (nvcc {summ.get('nvcc') or s1.get('nvcc') or '—'})",
            ]
            if summ.get("active_label"):
                act_s = f"{summ['active_label']} {summ.get('active_engine_version', '')}".strip()
                if summ.get("active_cuda"):
                    act_s += f" · CUDA {summ['active_cuda']}"
                pills.append(f"<span style='color:#c084fc;'><b>Active:</b></span> {act_s}")
            self.lbl_summary_pills.setText(" &nbsp;&nbsp;|&nbsp;&nbsp; ".join(pills))

            if drift or notes:
                msgs = []
                for d in drift:
                    msgs.append(f"<span style='color:#fbbf24;'><b>⚠ DRIFT ({d.get('scope', '')}):</b> {d.get('message', '')}</span>")
                for n in notes:
                    msgs.append(f"<span style='color:#94a3b8;'>ⓘ {n.get('message', '')}</span>")
                self.lbl_alerts.setText("<br>".join(msgs))
                border = "#f59e0b" if drift else "#1e3a5f"
                bg = "#1e160a" if drift else "#0c1724"
                self.lbl_alerts.setStyleSheet(
                    f"background: {bg}; border: 1px solid {border}; border-radius: 7px; padding: 6px 10px; font-size: 11px;"
                )
                self.lbl_alerts.setVisible(True)
            else:
                self.lbl_alerts.setVisible(False)

            self._clear_layout(self.rt_layout)
            for rt in runtimes:
                act = bool(rt.get("active"))
                card = QFrame()
                card.setObjectName("RuntimeCardActive" if act else "RuntimeCard")
                clay = QVBoxLayout(card)
                clay.setContentsMargins(13, 10, 13, 10)
                clay.setSpacing(6)

                row_hdr = QHBoxLayout()
                lbl_name = QLabel(f"{rt.get('label') or rt.get('family') or '?'}")
                lbl_name.setStyleSheet(
                    f"background: transparent; color: {'#76b900' if act else '#f8fafc'}; font-size: 13px; font-weight: 800;"
                )
                row_hdr.addWidget(lbl_name)
                if rt.get("engine_version"):
                    lbl_ev = QLabel(str(rt["engine_version"]))
                    lbl_ev.setStyleSheet("background: #172030; color: #cbd5e1; border-radius: 5px; padding: 2px 7px; font-family: monospace; font-size: 10px; font-weight: 700;")
                    row_hdr.addWidget(lbl_ev)
                if act:
                    lbl_act = QLabel("● ACTIVE")
                    lbl_act.setStyleSheet("background: #14331a; color: #76b900; border-radius: 5px; padding: 2px 7px; font-size: 10px; font-weight: 800;")
                    row_hdr.addWidget(lbl_act)
                row_hdr.addStretch(1)
                if rt.get("cuda_version"):
                    cnote = f" ({rt['cuda_note']})" if rt.get("cuda_note") else ""
                    lbl_c = QLabel(f"CUDA {rt['cuda_version']}{cnote}")
                    lbl_c.setStyleSheet("background: #0e2538; color: #38bdf8; border: 1px solid #1e4b6e; border-radius: 5px; padding: 2px 8px; font-family: monospace; font-size: 10px; font-weight: 700;")
                    row_hdr.addWidget(lbl_c)
                sync_v = str(rt.get("nodes_sync") or "unknown")
                if sync_v in ("match", "drift", "s1_only"):
                    s_txt = {"match": "N1↔N2 MATCH", "drift": "⚠ N1↔N2 DRIFT", "s1_only": "N1 ONLY"}[sync_v]
                    s_sty = {
                        "match": "background: #14331a; color: #22c55e;",
                        "drift": "background: #33270d; color: #fbbf24;",
                        "s1_only": "background: #172030; color: #94a3b8;",
                    }[sync_v]
                    lbl_s = QLabel(s_txt)
                    lbl_s.setStyleSheet(f"{s_sty} border-radius: 5px; padding: 2px 7px; font-size: 10px; font-weight: 700;")
                    row_hdr.addWidget(lbl_s)
                clay.addLayout(row_hdr)

                models_str = ", ".join(rt.get("models") or []) or "—"
                art = rt.get("artifact") or ""
                arch = rt.get("arch") or ""
                iid = rt.get("image_id") or ""
                meta_bits = [f"<b>Models:</b> {models_str}"]
                if art:
                    id_bit = f" [{iid}]" if iid and iid != art else ""
                    meta_bits.append(f"<b>Image/Bin:</b> {art}{id_bit}")
                if arch:
                    meta_bits.append(f"<b>Arch:</b> {arch}")
                lbl_sub = QLabel(" &nbsp;·&nbsp; ".join(meta_bits))
                lbl_sub.setWordWrap(True)
                lbl_sub.setStyleSheet("background: transparent; color: #94a3b8; font-size: 11px;")
                clay.addWidget(lbl_sub)

                pkgs = rt.get("packages") or {}
                pkg_items = [
                    f"<span style='color:#38bdf8;'><b>{k}:</b></span> <span style='color:#e2e8f0;'>{v}</span>"
                    for k, v in pkgs.items()
                    if k not in ("Engine", "CUDA")
                ]
                if rt.get("packages_pending"):
                    pkg_items.append("<span style='color:#64748b;'><i>(additional pip packages probe automatically on idle)</i></span>")
                lbl_pkgs = QLabel(" &nbsp;&nbsp;·&nbsp;&nbsp; ".join(pkg_items) or "<span style='color:#64748b;'>No extra packages detected</span>")
                lbl_pkgs.setWordWrap(True)
                lbl_pkgs.setStyleSheet("background: #0b1018; border: 1px solid #1a2434; border-radius: 6px; padding: 6px 9px; font-family: monospace; font-size: 11px;")
                clay.addWidget(lbl_pkgs)

                self.rt_layout.addWidget(card)
            self.rt_layout.addStretch(1)

            s1_host = s1.get("host") or "node-1"
            s2_host = s2.get("host") or "node-2"
            self.tbl_nodes.setHorizontalHeaderLabels([
                "Component",
                f"Node 1 ({s1_host})" if s2 else f"Node ({s1_host})",
                f"Node 2 ({s2_host})" if s2 else "Node 2 (offline)",
                "Sync",
            ])

            node_rows: list[tuple[str, str, str]] = []
            def _add_pair(label: str, v1: str, v2: str):
                node_rows.append((label, v1 or "—", v2 or "—"))

            _add_pair("GPU", s1.get("gpu_name", ""), s2.get("gpu_name", ""))
            _add_pair("NVIDIA Driver", s1.get("driver", ""), s2.get("driver", ""))
            _add_pair("Driver Max CUDA", s1.get("driver_cuda", ""), s2.get("driver_cuda", ""))
            _add_pair("Host CUDA SDK", s1.get("host_cuda", ""), s2.get("host_cuda", ""))
            _add_pair("nvcc / cudart", f"{s1.get('nvcc', '')} / {s1.get('cudart', '')}".strip(" /"), f"{s2.get('nvcc', '')} / {s2.get('cudart', '')}".strip(" /") if s2 else "")
            _add_pair("DGX OS", s1.get("dgx_os", ""), s2.get("dgx_os", ""))
            _add_pair("Kernel", s1.get("kernel", ""), s2.get("kernel", ""))
            _add_pair("Docker Engine", s1.get("docker", ""), s2.get("docker", ""))
            _add_pair("NVIDIA Container Toolkit", s1.get("container_toolkit", ""), s2.get("container_toolkit", ""))
            _add_pair("RDMA (rdma-core)", s1.get("rdma_core", ""), s2.get("rdma_core", ""))
            _add_pair("WarpGrid Binary", s1.get("warpgrid", ""), s2.get("warpgrid", ""))
            _add_pair("Host NCCL", s1.get("nccl_host", ""), s2.get("nccl_host", ""))
            _add_pair("Host Python", s1.get("python", ""), s2.get("python", ""))

            s1_ml = s1.get("host_ml_packages") or {}
            s2_ml = s2.get("host_ml_packages") or {}
            if s1_ml or s2_ml:
                _add_pair(
                    "Host ML Packages",
                    ", ".join(f"{k}={v}" for k, v in sorted(s1_ml.items())) or "none",
                    (", ".join(f"{k}={v}" for k, v in sorted(s2_ml.items())) or "none") if s2 else "",
                )

            all_imgs = sorted(set((s1.get("docker_images") or {}).keys()) | set((s2.get("docker_images") or {}).keys()))
            for img_ref in all_imgs:
                _add_pair(
                    f"Image: {img_ref}",
                    (s1.get("docker_images") or {}).get(img_ref, "missing"),
                    (s2.get("docker_images") or {}).get(img_ref, "missing") if s2 else "",
                )

            self.tbl_nodes.setRowCount(len(node_rows))
            for r_i, (lbl, v1, v2) in enumerate(node_rows):
                if not s2:
                    st_txt, st_col = "—", "#64748b"
                elif v1 == v2:
                    st_txt, st_col = "OK", "#22c55e"
                else:
                    st_txt, st_col = "DIFF", "#fbbf24"
                for c_i, val in enumerate((lbl, v1, v2, st_txt)):
                    it = QTableWidgetItem(val)
                    if c_i == 3:
                        it.setTextAlignment(Qt.AlignCenter)
                        it.setForeground(QColor(st_col))
                    elif c_i == 0:
                        it.setForeground(QColor("#94a3b8"))
                    self.tbl_nodes.setItem(r_i, c_i, it)

            self.txt_raw.setPlainText(json.dumps(env, indent=2))
            self.lbl_meta.setText(f"Collected: {env.get('collected_at') or '—'}  ·  Endpoint: {_gateway_url()}/spark/env")

    class MainWindow(QMainWindow):
        def __init__(self, col: TelemetryCollector | None, sec: float, start_worker: bool = True, hostname: str | None = None):
            super().__init__()
            host_label = (col.hostname if col is not None else (hostname or socket.gethostname().split(".")[0]))
            self.setWindowTitle(f"DGX Spark Cluster Telemetry — {host_label}")
            self._hostname = host_label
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
                QPushButton#BtnStack { border-color: #1e4b6e; color: #7dd3fc; }
                QPushButton#BtnStack:hover { border-color: #38bdf8; background: #12283d; color: #e0f2fe; }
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
            self.lbl_host = QLabel(f" {self._hostname} ")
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

            self.btn_stack = QPushButton("Stack")
            self.btn_stack.setObjectName("BtnStack")
            self.btn_stack.setToolTip("Inspect NVIDIA driver, CUDA versions, Node 1 vs Node 2 sync, and per-model package stacks")
            self.btn_stack.clicked.connect(self._on_open_stack)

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
            hdr.addWidget(self.btn_stack)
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
            self._gpu_graph_mode = "All"
            self.btn_gpu_mode = QPushButton("All")
            self.btn_gpu_mode.setFixedSize(46, 18)
            self.btn_gpu_mode.setCursor(Qt.PointingHandCursor)
            self.btn_gpu_mode.setToolTip("Cycle graph overlay: All (GPU solid + CPU dashed) · GPU only · CPU only")
            self.btn_gpu_mode.setStyleSheet(
                "QPushButton { background: #142234; color: #7dd3fc; border: 1px solid #243b55; "
                "border-radius: 9px; padding: 0px 6px; font-size: 9px; font-weight: 700; }"
                "QPushButton:hover { border-color: #38bdf8; color: #f0f9ff; }"
            )
            self.btn_gpu_mode.clicked.connect(self._cycle_gpu_graph_mode)
            self.g_gpu = SmoothGraphWidget(
                "Dual-Node GB10 GPU / CPU & Thermals", "",
                [
                    ("G1%", "#22c55e"), ("G2%", "#00d4ff"), ("G1°C", "#f59e0b"), ("G2°C", "#fb7185"),
                    ("C1%", "#a3e635"), ("C2%", "#38bdf8"), ("C1°C", "#c084fc"), ("C2°C", "#f472b6"),
                ],
                fixed_max=100.0, show_peak=False,
                dashed_indices={4, 5, 6, 7},
                mode_button=self.btn_gpu_mode,
                info_badge=_mk_info("graph_gpu", "#22c55e", "Dual-node GPU (solid) & CPU (dashed) load & temperatures"),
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
            self.lbl_stack = QLabel("Stack: —")
            self.lbl_stack.setWordWrap(True)
            self.lbl_stack.setCursor(Qt.PointingHandCursor)
            self.lbl_stack.setToolTip("Click to view full CUDA, NVIDIA driver, and per-model runtime package versions")
            self.lbl_stack.setStyleSheet("background: transparent; font-family: monospace; font-size: 10px; color: #7dd3fc;")
            self.lbl_stack.mousePressEvent = self._on_stack_label_clicked
            self.lbl_disk = QLabel("NVMe: —")
            self.lbl_disk.setStyleSheet("background: transparent; font-size: 10px; color: #94a3b8;")
            l_lay.addLayout(l_hdr_row)
            l_lay.addWidget(self.lbl_rdma)
            l_lay.addWidget(self.lbl_nodes_mem)
            l_lay.addWidget(self.lbl_services)
            l_lay.addWidget(self.lbl_queue)
            l_lay.addWidget(self.lbl_stack)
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

            self._collector = col
            if start_worker and col is not None:
                self.worker = PollWorker(col, sec)
                self.worker.updated.connect(self._on_update)
                self.worker.start()
            else:
                self.worker = None

        def _on_open_stack(self):
            env_data = (self._last_snap or {}).get("env") or {}
            dlg = StackEnvDialog(env_data, self._collector, parent=self)
            dlg.exec_()

        def _on_stack_label_clicked(self, _event):
            self._on_open_stack()

        def _cycle_gpu_graph_mode(self):
            order = ("All", "GPU", "CPU")
            nxt = order[(order.index(self._gpu_graph_mode) + 1) % len(order)]
            self._gpu_graph_mode = nxt
            self.btn_gpu_mode.setText(nxt)
            if nxt == "GPU":
                self.g_gpu.set_visible_indices({0, 1, 2, 3})
            elif nxt == "CPU":
                self.g_gpu.set_visible_indices({4, 5, 6, 7})
            else:
                self.g_gpu.set_visible_indices(None)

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
            return _freeze_rows_with_traces(self._recent_rows, live_active_rec=self._live_active_rec)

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
            env_line, _ = _format_env_oneliner(self._last_snap.get("env"), self._last_snap.get("cluster_memory"))
            env_suffix = f"  ·  {env_line}" if env_line else ""
            footer = f"DGX Spark Telemetry  ·  Captured {ts}  ·  {self._hostname}  ·  {model} ({engine}){env_suffix}"
            header_meta = f"{model} ({engine})  ·  {ts}{env_suffix}"
            export_report_to_pdf(pix, out_path, footer, rows=rows, header_meta=header_meta)

        def _on_export_pdf(self):
            # Freeze exact full-layout frame AND full expanded inference traces at the millisecond of button depression
            frozen_pix = self.grab()
            frozen_rows = self._freeze_rows_with_traces()
            default_file, captured_at = _default_pdf_path(self._last_snap)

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

        def _on_update(self, s: dict, push_graphs: bool = True):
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
            ctx_len = int(wg.get("context_length") or 0)
            rt_parts = [wg["model"], rt.get("weight_format", ""), rt.get("kv_format", ""), f"{_fmt_ctx_short(ctx_len)} ctx" if ctx_len > 0 else ""]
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
                "plusten": "PLUSTEN MTP + COPY DRAFT",
                "warpgrid": "DSPARK SPECULATION",
                "ds41fast": "DS41 SPECULATION (SAM+DRAFT)",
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
            ctx_sub = f"Ctx {_fmt_ctx_short(ctx_len)} · " if ctx_len > 0 else ""
            self.card_slots.set_alert("#f59e0b" if preempts > 0 else None)
            self.card_slots.set_data(
                f"{wg['active_slots']}/{wg['max_slots']} slots",
                f"{ctx_sub}KV {fmt_k(wg['kv_tokens'])}/{fmt_k(wg['kv_cap'])} ({wg['kv_pct']:.1f}%) · {wg['requests_total']}r{pre_txt}",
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
            p_chips = []
            if ctx_len > 0:
                p_chips.append(f"<span style='color:#c084fc;'><b>Max&nbsp;Ctx:</b>&nbsp;{_fmt_ctx_short(ctx_len)}</span>")
            p_chips.extend([
                f"<span style='color:#38bdf8;'><b>Avg&nbsp;In:</b>&nbsp;{fmt_k(ps.get('avg_prompt_tok', 0))}</span>",
                f"<span style='color:#76b900;'><b>Avg&nbsp;Out:</b>&nbsp;{fmt_k(ps.get('avg_gen_tok', 0))}</span>",
                f"<span style='color:#22c55e;'><b>Computed:</b>&nbsp;{fmt_k(ps.get('prompt_computed_tok', 0))}</span>",
                f"<span style='color:#00d4ff;'><b>Cached:</b>&nbsp;{fmt_k(ps.get('prompt_cached_tok', 0))}"
                + (f"&nbsp;(~{ps['prefill_saved_s']:.1f}s&nbsp;saved)" if ps.get("prefill_saved_s", 0) > 0.1 else "")
                + "</span>",
            ])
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
            cc = s.get("cluster_cpu") or {}
            s1c = cc.get("s1") or {}
            s2c = cc.get("s2") or {}
            local_cpu = s.get("cpu") or {}
            has_c1 = bool(s1c.get("available") or ("util_pct" in s1c) or ("temp_c" in s1c))
            has_c2 = bool(s2c.get("available") or ("util_pct" in s2c) or ("temp_c" in s2c))
            if not has_c1 and not has_c2 and local_cpu.get("available"):
                s1c = local_cpu
                has_c1 = True
            has_s1 = ("util_pct" in s1g) or ("power_w" in s1g)
            has_s2 = ("util_pct" in s2g) or ("power_w" in s2g)
            if not has_s1 and not has_s2 and gpu.get("available"):
                s1g = gpu
                has_s1 = True
            throttled = bool(cg.get("s1_throttled") or cg.get("s2_throttled"))
            total_w = round(float(s1g.get("power_w", 0.0)) + float(s2g.get("power_w", 0.0)), 1)
            if total_w <= 0.0:
                total_w = float(cg.get("total_power_w", 0.0))
            tpw = float(cg.get("tok_per_watt", 0.0))
            if has_s1 or has_s2:
                self.card_gpu.set_alert("#ef4444" if throttled else None)
                sub_parts = []
                utils = []
                if has_s1:
                    s1_clk = f"{s1g.get('clock_mhz', 0):.0f}MHz" if s1g.get("clock_mhz") else "?MHz"
                    sub_parts.append(f"S1 {s1_clk} {s1g.get('temp_c', 0):.0f}°")
                    utils.append(float(s1g.get("util_pct", 0.0)))
                elif has_s2:
                    sub_parts.append("S1 N/A")
                if has_s2:
                    s2_clk = f"{s2g.get('clock_mhz', 0):.0f}MHz" if s2g.get("clock_mhz") else "?MHz"
                    sub_parts.append(f"S2 {s2_clk} {s2g.get('temp_c', 0):.0f}°")
                    utils.append(float(s2g.get("util_pct", 0.0)))
                if has_c1 and has_c2 and (s1c.get("temp_c", 0) > 0 or s2c.get("temp_c", 0) > 0):
                    sub_parts.append(f"CPU {s1c.get('temp_c', 0):.0f}°/{s2c.get('temp_c', 0):.0f}°")
                elif has_c1 and s1c.get("temp_c", 0) > 0:
                    sub_parts.append(f"N1 CPU {s1c.get('util_pct', 0):.0f}% {s1c.get('temp_c', 0):.0f}°")
                elif has_c2 and s2c.get("temp_c", 0) > 0:
                    sub_parts.append(f"N2 CPU {s2c.get('util_pct', 0):.0f}% {s2c.get('temp_c', 0):.0f}°")
                avg_util = (sum(utils) / len(utils)) if utils else 0.0
                partial_tag = " (N2)" if (has_s2 and not has_s1) else ""
                if throttled:
                    self.card_gpu.set_data(
                        f"THROTTLE · {total_w:.0f}W{partial_tag}",
                        " · ".join(sub_parts),
                        pct=avg_util,
                    )
                else:
                    self.card_gpu.set_data(
                        f"{total_w:.1f}W{partial_tag} · {tpw:.2f} t/W",
                        " · ".join(sub_parts),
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
                s1_gstr = f"  GPU {s1g['util_pct']:.0f}% {s1g['temp_c']:.0f}°C {s1g['power_w']:.0f}W" if has_s1 else ""
                s2_gstr = f"  GPU {s2g['util_pct']:.0f}% {s2g['temp_c']:.0f}°C {s2g['power_w']:.0f}W" if has_s2 else ""
                s1_cstr = f"  CPU {s1c.get('util_pct', 0):.0f}% {s1c.get('temp_c', 0):.0f}°C" if has_c1 else ""
                s2_cstr = f"  CPU {s2c.get('util_pct', 0):.0f}% {s2c.get('temp_c', 0):.0f}°C" if has_c2 else ""
                self.lbl_nodes_mem.setText(
                    f"S1: {s1m['used_gib']:5.1f}/{s1m['total_gib']:.1f}G ({s1m['avail_gib']:4.1f}G free){s1_gstr}{s1_cstr}\n"
                    f"S2: {s2m['used_gib']:5.1f}/{s2m['total_gib']:.1f}G ({s2m['avail_gib']:4.1f}G free){s2_gstr}{s2_cstr}"
                )
            else:
                self.card_mem.set_data(
                    f"{mem.get('used_gib', 0):.1f}/{mem.get('total_gib', 0):.0f} GiB",
                    f"Free {mem.get('avail_gib', 0):.1f}G · Swap {mem.get('swap_used_gib', 0):.1f}G (1 node)",
                    pct=mem.get("used_pct", 0),
                )
                one_c = s1c if has_c1 else (s2c if has_c2 else {})
                c_txt = f"  CPU {one_c.get('util_pct', 0):.0f}% {one_c.get('temp_c', 0):.0f}°C" if (has_c1 or has_c2) else ""
                self.lbl_nodes_mem.setText(
                    f"Local ({s['host']}): {mem.get('used_gib', 0):.1f}/{mem.get('total_gib', 0):.1f} GiB{c_txt}"
                )

            # Graphs
            if push_graphs:
                pts = _extract_graph_points(s)
                self.g_tps.push(pts["tps"])
                self.g_gpu.push(pts["gpu"])
                self.g_rdma.push(pts["rdma"])
                self.g_mem.push(pts["mem"])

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
            env_txt, env_drift = _format_env_oneliner(s.get("env"), s.get("cluster_memory"))
            if env_txt:
                if env_drift > 0:
                    self.lbl_stack.setText(f"Stack: {env_txt}  ⚠ {env_drift} DRIFT")
                    self.lbl_stack.setStyleSheet("background: transparent; font-family: monospace; font-size: 10px; color: #fbbf24; font-weight: 700;")
                    self.btn_stack.setText(f"Stack ⚠{env_drift}")
                    self.btn_stack.setStyleSheet("background: #33270d; color: #fbbf24; border: 1px solid #f59e0b; border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11px;")
                else:
                    self.lbl_stack.setText(f"Stack: {env_txt}")
                    self.lbl_stack.setStyleSheet("background: transparent; font-family: monospace; font-size: 10px; color: #7dd3fc;")
                    self.btn_stack.setText("Stack")
                    self.btn_stack.setStyleSheet("")
            else:
                self.lbl_stack.setText("Stack: Click to inspect CUDA, driver & model packages")
                self.lbl_stack.setStyleSheet("background: transparent; font-family: monospace; font-size: 10px; color: #64748b;")
            dk = s.get("disk") or {}
            cd = s.get("cluster_disk") or {}
            s1d, s2d = cd.get("s1") or {}, cd.get("s2") or {}
            if s1d and s2d:
                self.lbl_disk.setText(
                    f"NVMe: N1 {s1d.get('free_tb', 0):.2f}/{s1d.get('total_tb', 0):.2f} TB free ({s1d.get('used_pct', 0):.0f}%) · "
                    f"N2 {s2d.get('free_tb', 0):.2f}/{s2d.get('total_tb', 0):.2f} TB free ({s2d.get('used_pct', 0):.0f}%)  ·  Endpoint: {wg['endpoint']}"
                )
            else:
                one_d = s1d or s2d or dk
                self.lbl_disk.setText(
                    f"NVMe Storage: {one_d.get('free_tb', 0):.2f} TB free of {one_d.get('total_tb', 0):.2f} TB ({one_d.get('used_pct', 0):.0f}% used)  ·  Endpoint: {wg['endpoint']}"
                )

            # Update LIVE NOW activity banner (shows exact phase + rolling thought/tool/answer snippet)
            streaming_rec = next((r for r in s["recent"] if r.get("finish") == "streaming"), None)
            self._live_active_rec = streaming_rec
            if streaming_rec:
                ph = streaming_rec.get("live_phase") or "thinking"
                snip = streaming_rec.get("live_snippet") or streaming_rec.get("prompt_topic") or ""
                el = float(streaming_rec.get("total_s") or 0.0)
                gen_n = int(streaming_rec.get("gen") or 0)
                live_ctx_tok = int(streaming_rec.get("prompt") or 0) + gen_n
                ctx_badge = f" · ctx {fmt_k(live_ctx_tok)}/{_fmt_ctx_short(ctx_len)}" if (ctx_len > 0 and live_ctx_tok > 0) else ""
                if ph == "prefilling":
                    accent, bg, badge = "#f59e0b", "#1e160a", f"● PREFILLING ({el:.1f}s{ctx_badge})"
                    txt = f"Prompt: {streaming_rec.get('prompt_topic') or snip}"
                elif ph == "tool_call":
                    tname = streaming_rec.get("live_tool") or "tool"
                    accent, bg, badge = "#c084fc", "#1c1029", f"● CALLING {tname}{ctx_badge}"
                    txt = snip or "(streaming arguments…)"
                elif ph == "writing":
                    accent, bg, badge = "#76b900", "#0f1e12", f"● WRITING ({gen_n} tok · {el:.0f}s{ctx_badge})"
                    txt = snip
                else:
                    accent, bg, badge = "#00d4ff", "#0c1b29", f"● THINKING ({gen_n} tok · {el:.0f}s{ctx_badge})"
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
            if self.worker is not None:
                self.worker.stop()
            super().closeEvent(event)

    return QApplication, MainWindow, export_report_to_pdf


def run_gui(collector: TelemetryCollector, interval: float):
    try:
        QApplication, MainWindow, _ = _build_gui_components()
    except ImportError as e:
        sys.exit(f"{e} Use CLI mode without --gui.")
    app = QApplication(sys.argv)
    win = MainWindow(collector, interval)
    win.show()
    sys.exit(app.exec_())


def render_gui_pdf_offscreen(
    snap: dict,
    out_path: str,
    history: list[dict] | None = None,
    rows: list[dict] | None = None,
    captured_at: str | None = None,
    hostname: str | None = None,
) -> str:
    """Render the exact GUI multi-page PDF headlessly using QT_QPA_PLATFORM=offscreen."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QApplication, MainWindow, _ = _build_gui_components()
    out_file = Path(out_path).expanduser()
    if not str(out_file).lower().endswith(".pdf"):
        out_file = Path(str(out_file) + ".pdf")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    final_path = str(out_file)

    app = QApplication.instance() or QApplication(["spark-telemetry"])
    host = hostname or snap.get("host") or socket.gethostname().split(".")[0]
    win = MainWindow(None, 1.0, start_worker=False, hostname=host)
    hist_list = list(history or [])
    if len(hist_list) > 60:
        win.cmb_window.setCurrentText("5m")
    for pt in hist_list:
        if isinstance(pt, dict):
            if pt.get("tps"):
                win.g_tps.push(pt["tps"])
            if pt.get("gpu"):
                win.g_gpu.push(pt["gpu"])
            if pt.get("rdma"):
                win.g_rdma.push(pt["rdma"])
            if pt.get("mem"):
                win.g_mem.push(pt["mem"])

    win._on_update(snap, push_graphs=(not hist_list))
    win.resize(1380, 880)
    win.show()
    app.processEvents()
    win.repaint()
    app.processEvents()
    frozen_pix = win.grab()

    if rows is None:
        recent_all = list(snap.get("recent") or [])
        live_rec = next((r for r in recent_all if r.get("finish") == "streaming"), None)
        frozen_rows = _freeze_rows_with_traces(recent_all[:10], live_active_rec=live_rec)
    else:
        frozen_rows = list(rows)

    win._capture_to_pdf(
        final_path,
        frozen_pix=frozen_pix,
        captured_at=captured_at,
        frozen_rows=frozen_rows,
    )
    win.close()
    app.processEvents()
    return final_path


def _run_pdf_worker(out_path: str) -> None:
    raw = sys.stdin.read()
    if not raw.strip():
        sys.exit("PDF worker received empty payload on stdin.")
    payload = json.loads(raw)
    render_gui_pdf_offscreen(
        snap=payload.get("snap") or {},
        out_path=out_path,
        history=payload.get("history") or [],
        rows=payload.get("rows"),
        captured_at=payload.get("captured_at"),
        hostname=payload.get("hostname"),
    )


def run_pdf_oneshot(collector: TelemetryCollector, out_path: str | None = None) -> str:
    """Collect a warm dual-sample telemetry snapshot and export the GUI-style PDF headlessly."""
    s1 = collector.sample()
    h1 = _extract_graph_points(s1)
    time.sleep(0.5)
    s2 = collector.sample()
    h2 = _extract_graph_points(s2)
    now_dt = datetime.now().astimezone()
    if out_path:
        target_path = str(Path(out_path).expanduser())
        if not target_path.lower().endswith(".pdf"):
            target_path += ".pdf"
        captured_at = now_dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    else:
        target_path, captured_at = _default_pdf_path(s2, now_dt=now_dt)
    recent_all = list(s2.get("recent") or [])
    live_rec = next((r for r in recent_all if r.get("finish") == "streaming"), None)
    frozen_rows = _freeze_rows_with_traces(recent_all[:10], live_active_rec=live_rec)
    ok, res = _export_pdf_via_subprocess(
        s2,
        target_path,
        history=[h1, h2],
        rows=frozen_rows,
        captured_at=captured_at,
        hostname=s2.get("host"),
    )
    if not ok:
        sys.exit(f"PDF export failed: {res}")
    print(f"Saved PDF: {res} ({len(frozen_rows)} req row(s))")
    return res


def main():
    global _GATEWAY_URL_OVERRIDE
    p = argparse.ArgumentParser(description="DGX Spark Cluster Telemetry (Interactive SSH TUI + PyQt5 GUI)")
    p.add_argument("--gui", action="store_true", help="Launch desktop GUI with live graphs")
    p.add_argument("--once", action="store_true", help="Print a single snapshot in terminal and exit")
    p.add_argument("--env", action="store_true", help="Print cluster CUDA, driver, and per-model runtime versions and exit")
    p.add_argument("--json", action="store_true", help="Output a single JSON telemetry snapshot and exit")
    p.add_argument("--pdf", nargs="?", const="", default=None, metavar="PATH", help="Export GUI-style multi-page PDF snapshot headlessly and exit (optional output path)")
    p.add_argument("--_render-pdf-worker", dest="render_pdf_worker", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1.0)")
    p.add_argument("--url", type=str, default=None, help="Explicit inference backend/metrics URL (auto-discovers local ports if omitted)")
    p.add_argument("--gateway-url", type=str, default=None, help="Explicit spark-gateway URL (overrides SPARK_GATEWAY_URL / cluster.env)")
    p.add_argument("--compact", action="store_true", help="Start TUI in compact 2-column layout (default)")
    p.add_argument("--full", action="store_true", help="Start TUI in wide 4-column full layout instead of default compact mode")
    p.add_argument("--ascii", action="store_true", help="Use ASCII bars/sparklines instead of Unicode blocks")
    args = p.parse_args()

    if args.gateway_url:
        _GATEWAY_URL_OVERRIDE = args.gateway_url.rstrip("/")

    if args.render_pdf_worker:
        _run_pdf_worker(args.render_pdf_worker)
        return

    collector = TelemetryCollector(explicit_url=args.url)
    if args.json:
        collector.sample()
        time.sleep(0.3)
        print(json.dumps(collector.sample(), indent=2))
    elif args.pdf is not None:
        run_pdf_oneshot(collector, out_path=(args.pdf or None))
    elif args.gui:
        run_gui(collector, max(0.5, args.interval))
    else:
        compact_start = True if args.compact else (not args.full)
        run_cli(collector, once=args.once, interval=max(0.5, args.interval), compact=compact_start, ascii_mode=args.ascii, env_only=args.env)


if __name__ == "__main__":
    main()
