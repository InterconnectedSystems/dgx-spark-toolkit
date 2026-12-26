#!/usr/bin/env python3
"""Controlled performance benchmark (1 cold + 3 warm runs) for any OpenAI-compatible server.

Uses synthetic prompts only; never logs credentials or user chat data.
Works against vLLM, WarpGrid, llama.cpp, SGLang, or spark-gateway.
Usage:
  python3 diagnostics/bench-perf.py [--url http://127.0.0.1:4000] [--model MODEL] [--evidence out.txt]
"""
import argparse
import json
import os
import statistics
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

DEFAULT_BASE = os.environ.get("SPARK_GATEWAY_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_KEY_PATH = Path(os.environ.get("SPARK_KEY_PATH", str(Path.home() / ".config/spark-local/inference.key")))
PROMPT = (
    "Explain in five concise numbered points how direct RDMA over Converged Ethernet "
    "reduces latency for tensor-parallel language model inference between two nodes."
)


def run_once(base: str, key: str, model: str):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
        "temperature": 0,
        "max_tokens": 512,
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    first_any = None
    first_content = None
    done = False
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or rc) and first_any is None:
                    first_any = time.monotonic() - t0
                if c and first_content is None:
                    first_content = time.monotonic() - t0
    total = time.monotonic() - t0
    if not done:
        raise RuntimeError("Incomplete SSE stream")
    return {
        "total_s": round(total, 2),
        "first_any_s": round(first_any, 2) if first_any is not None else None,
        "first_content_s": round(first_content, 2) if first_content is not None else None,
        "usage": usage,
    }


def main():
    ap = argparse.ArgumentParser(description="Controlled 1-cold + 3-warm tok/s benchmark for DGX Spark inference servers")
    ap.add_argument("--url", default=DEFAULT_BASE, help="Base server URL (default: http://127.0.0.1:8000)")
    ap.add_argument("--model", default=None, help="Model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--key-file", type=Path, default=DEFAULT_KEY_PATH, help="Optional Bearer API key file")
    ap.add_argument("--evidence", type=Path, default=None, help="Optional output file for sanitized benchmark log")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    key = args.key_file.read_text(encoding="utf-8").strip() if args.key_file and args.key_file.is_file() else ""
    hdrs = {"Authorization": f"Bearer {key}"} if key else {}
    model = args.model
    if not model:
        req = urllib.request.Request(f"{base}/v1/models", headers=hdrs)
        with urllib.request.urlopen(req, timeout=15) as r:
            model = json.load(r)["data"][0]["id"]

    lines = [
        "# DGX Spark Cluster Benchmark Record (Sanitized)",
        f"Timestamp: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Endpoint: {base}",
        f"Model: {model}",
    ]

    results = []
    e2e_tps = []
    for label in ("cold", "warm1", "warm2", "warm3"):
        res = run_once(base, key, model)
        results.append((label, res))
        comp = int((res.get("usage") or {}).get("completion_tokens") or 0)
        gen_s = max(0.01, (res["total_s"] - (res["first_any_s"] or 0.0)))
        tps = round(comp / gen_s, 2) if comp > 0 else 0.0
        if label != "cold" and tps > 0:
            e2e_tps.append(tps)
        msg = f"RUN {label}: total={res['total_s']}s first_tok={res['first_any_s']}s first_content={res['first_content_s']}s approx_tps={tps} usage={res['usage']}"
        print(msg, flush=True)
        lines.append(msg)

    if e2e_tps:
        med_tps = round(statistics.median(e2e_tps), 2)
        summary = f"MEDIAN warm decode tok/s ({len(e2e_tps)} runs): {med_tps} (runs={e2e_tps})"
        print(summary)
        lines.append(summary)

    try:
        mem = subprocess.check_output(["free", "-h"], text=True).strip()
        lines.append("Memory after benchmark:\n" + mem)
    except Exception:
        pass

    out = "\n".join(lines) + "\n"
    if args.evidence:
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(out, encoding="utf-8")
        print(f"Wrote benchmark evidence to {args.evidence}")


if __name__ == "__main__":
    main()
