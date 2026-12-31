#!/usr/bin/env python3
"""Minimal read-only node memory & GPU reporter bound strictly to the private DAC IP.

Runs on Spark 2 (10.77.0.2:4001) so Spark 1's telemetry bridge can report combined
2-node cluster memory (S1 + S2) without SSH polling or LAN exposure.
"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from urllib.parse import parse_qs, urlparse

_TELEM_DIR = str(Path(__file__).resolve().parent)
if _TELEM_DIR not in sys.path:
    sys.path.insert(0, _TELEM_DIR)
try:
    import spark_env as _spark_env
except Exception:
    _spark_env = None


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

BIND_IP = os.environ.get("NODE_MEM_BIND", os.environ.get("SPARK_NODE2_DAC_IP", "10.77.0.2"))
BIND_PORT = int(os.environ.get("NODE_MEM_PORT", "4001"))


def read_mem() -> dict:
    info = {}
    for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        k, rest = ln.split(":", 1)
        info[k] = int(rest.strip().split()[0]) * 1024
    tot = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", 0)
    used = max(0, tot - avail)
    st = info.get("SwapTotal", 0)
    sf = info.get("SwapFree", 0)
    su = max(0, st - sf)
    gib = 1024 ** 3
    return {
        "host": socket.gethostname().split(".")[0],
        "total_gib": round(tot / gib, 2),
        "used_gib": round(used / gib, 2),
        "avail_gib": round(avail / gib, 2),
        "used_pct": round((used / tot * 100.0) if tot else 0.0, 1),
        "swap_total_gib": round(st / gib, 2),
        "swap_used_gib": round(su / gib, 2),
        "swap_pct": round((su / st * 100.0) if st else 0.0, 1),
    }


def read_gpu() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,clocks.gr,pstate",
                "--format=csv,noheader,nounits",
            ],
            text=True, stderr=subprocess.DEVNULL, timeout=1.5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        def _f(idx: int) -> float:
            try:
                return float(parts[idx])
            except Exception:
                return 0.0
        return {
            "util_pct": _f(0),
            "temp_c": _f(1),
            "power_w": _f(2),
            "clock_mhz": _f(3),
            "pstate": parts[4] if len(parts) > 4 else "?",
        }
    except Exception:
        return {}


def read_disk() -> dict:
    try:
        p = Path.home() / "models"
        du = shutil.disk_usage(p if p.exists() else Path.home())
        tot, used, free = du.total, du.used, du.free
        tb = 1024 ** 4
        return {
            "total_tb": round(tot / tb, 2),
            "used_tb": round(used / tb, 2),
            "free_tb": round(free / tb, 2),
            "used_pct": round((used / tot * 100.0) if tot else 0.0, 1),
        }
    except Exception:
        return {}


_CPU_TRACKER = _spark_env.CpuUsageTracker() if _spark_env is not None else None
if _CPU_TRACKER is not None:
    _CPU_TRACKER.sample_pct()


def read_cpu() -> dict:
    if _spark_env is None:
        return {}
    try:
        return _spark_env.read_local_cpu(_CPU_TRACKER)
    except Exception:
        return {}


def read_env(force: bool = False) -> dict:
    if _spark_env is None:
        return {}
    try:
        return _spark_env.collect_node_env(force=force)
    except Exception:
        return {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path != "/mem":
            self.send_response(404)
            self.end_headers()
            return
        qs = parse_qs(parsed.query)
        force = (qs.get("refresh", [""])[0] in ("1", "true", "yes"))
        payload = json.dumps({
            "memory": read_mem(),
            "gpu": read_gpu(),
            "cpu": read_cpu(),
            "disk": read_disk(),
            "env": read_env(force=force),
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    srv = HTTPServer((BIND_IP, BIND_PORT), Handler)
    print(f"node-mem-agent listening on http://{BIND_IP}:{BIND_PORT}/mem", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
