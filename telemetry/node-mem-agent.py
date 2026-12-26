#!/usr/bin/env python3
"""Minimal read-only node memory & GPU reporter bound strictly to the private DAC IP.

Runs on Spark 2 (10.77.0.2:4001) so Spark 1's telemetry bridge can report combined
2-node cluster memory (S1 + S2) without SSH polling or LAN exposure.
"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess

BIND_IP = os.environ.get("NODE_MEM_BIND", "10.77.0.2")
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


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.split("?", 1)[0] != "/mem":
            self.send_response(404)
            self.end_headers()
            return
        payload = json.dumps({"memory": read_mem(), "gpu": read_gpu()}).encode("utf-8")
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
