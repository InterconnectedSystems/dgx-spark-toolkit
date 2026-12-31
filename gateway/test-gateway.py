#!/usr/bin/env python3
"""Offline fake-worker acceptance suite for gateway/spark-gateway.py.

Tests zero-load catalog, auth, alias rewriting, coalesced cold starts, active-stream lease hold
past idle timeout, non-interruptive model switching, 429 busy rejection, launch failure rollback,
automatic idle unload + cold restart, and Responses API reasoning_effort + incomplete-length fixes.
Uses zero GPU memory and zero network access.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("spark_gateway", os.path.join(TOOLS_DIR, "spark-gateway.py"))
gw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gw)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeBackendState:
    def __init__(self, expected_key: str):
        self.expected_key = expected_key
        self.lock = threading.Lock()
        self.loaded_model: str | None = None
        self.start_calls: list[str] = []
        self.stop_calls: list[str] = []
        self.fail_models: set[str] = set()
        self.start_delay_s: float = 0.15
        self.last_requests: list[dict] = []


class FakeBackendHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        st: FakeBackendState = self.server.state
        if self.path == "/v1/models":
            with st.lock:
                data = [{"id": st.loaded_model, "object": "model"}] if st.loaded_model else []
            raw = json.dumps({"object": "list", "data": data}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        st: FakeBackendState = self.server.state
        if self.headers.get("Authorization") != f"Bearer {st.expected_key}":
            self.send_response(401)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        with st.lock:
            st.last_requests.append(body)
            loaded = st.loaded_model

        prompt = (body.get("messages") or [{}])[-1].get("content", "")
        delay = 0.0
        if prompt.startswith("SLOW:"):
            delay = float(prompt.split(":", 1)[1])
        truncated = prompt == "TRUNCATE"
        finish_reason = "length" if truncated else "stop"
        reply_text = f"from={loaded}|effort={body.get('reasoning_effort')}|prompt={prompt}"

        if not body.get("stream"):
            if delay:
                time.sleep(delay)
            resp = {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "model": loaded,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": finish_reason,
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        chunks = [reply_text[:10], reply_text[10:]]
        if prompt == "TOOLCALL":
            evs = [
                {"id": "c1", "object": "chat.completion.chunk", "model": loaded, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":"}}]}, "finish_reason": None}]},
                {"id": "c2", "object": "chat.completion.chunk", "model": loaded, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"/etc/hosts\"}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 120, "completion_tokens": 18, "prompt_tokens_details": {"cached_tokens": 60}}},
            ]
            for ev in evs:
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        for i, ch in enumerate(chunks):
            if delay:
                time.sleep(delay / len(chunks))
            ev = {
                "id": "chatcmpl-fake",
                "object": "chat.completion.chunk",
                "model": loaded,
                "choices": [{
                    "index": 0,
                    "delta": {"content": ch},
                    "finish_reason": finish_reason if i == len(chunks) - 1 else None,
                }],
            }
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class FakeBackendController:
    def __init__(self, backend_port: int, state: FakeBackendState):
        self.port = backend_port
        self.state = state

    def backend_url(self, model: dict) -> str:
        return f"http://127.0.0.1:{self.port}"

    def probe_loaded_models(self, port: int = 8000) -> list[str]:
        with self.state.lock:
            return [self.state.loaded_model] if self.state.loaded_model else []

    def start_and_wait(self, model: dict) -> None:
        mid = model["backend_model_id"]
        with self.state.lock:
            self.state.start_calls.append(mid)
            should_fail = mid in self.state.fail_models
            delay = self.state.start_delay_s
        time.sleep(delay)
        if should_fail:
            raise RuntimeError(f"Simulated peer failure launching {mid}")
        with self.state.lock:
            self.state.loaded_model = mid

    def stop(self, model: dict) -> None:
        mid = model["backend_model_id"]
        with self.state.lock:
            self.state.stop_calls.append(mid)
            if self.state.loaded_model == mid:
                self.state.loaded_model = None


def http_req(url: str, method: str = "GET", body: dict | None = None, key: str | None = None, timeout: float = 10.0):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8")


def collect_sse_content(raw: str) -> tuple[str, bool]:
    parts = []
    done = False
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        val = line[5:].strip()
        if val == "[DONE]":
            done = True
            break
        ev = json.loads(val)
        delta = (ev.get("choices") or [{}])[0].get("delta") or {}
        if delta.get("content"):
            parts.append(delta["content"])
    return "".join(parts), done


def main():
    with tempfile.TemporaryDirectory() as tmp:
        key_file = os.path.join(tmp, "key")
        test_key = "test-secret-key-0123456789"
        with open(key_file, "w", encoding="utf-8") as fh:
            fh.write(test_key + "\n")

        backend_port = free_port()
        gw_port = free_port()
        reg_file = os.path.join(tmp, "models.json")
        state_file = os.path.join(tmp, "state.json")

        registry = {
            "schema_version": 1,
            "default_idle_timeout_s": 0.45,
            "switch_wait_timeout_s": 2.0,
            "max_waiting_requests": 4,
            "models": [
                {
                    "id": "Model-A",
                    "aliases": ["alias-a"],
                    "backend_model_id": "Model-A-Backend",
                    "runtime": "fake",
                    "nodes": ["spark-node1", "spark-node2"],
                    "port": backend_port,
                    "startup_timeout_s": 5,
                    "enabled": True,
                    "verified_live": True,
                },
                {
                    "id": "Model-B",
                    "aliases": ["alias-b"],
                    "backend_model_id": "Model-B-Backend",
                    "runtime": "fake",
                    "nodes": ["spark-node1", "spark-node2"],
                    "port": backend_port,
                    "startup_timeout_s": 5,
                    "enabled": True,
                    "verified_live": False,
                },
                {
                    "id": "Model-Fail",
                    "aliases": [],
                    "backend_model_id": "Model-Fail-Backend",
                    "runtime": "fake",
                    "nodes": ["spark-node1", "spark-node2"],
                    "port": backend_port,
                    "startup_timeout_s": 5,
                    "enabled": True,
                    "verified_live": False,
                },
                {
                    "id": "Model-Disabled",
                    "aliases": [],
                    "backend_model_id": "Model-Disabled-Backend",
                    "runtime": "fake",
                    "nodes": ["spark-node1"],
                    "port": backend_port,
                    "startup_timeout_s": 5,
                    "enabled": False,
                    "verified_live": False,
                },
            ],
        }
        with open(reg_file, "w", encoding="utf-8") as fh:
            json.dump(registry, fh)

        bstate = FakeBackendState(test_key)
        bstate.fail_models.add("Model-Fail-Backend")
        bsrv = ThreadingHTTPServer(("127.0.0.1", backend_port), FakeBackendHandler)
        bsrv.state = bstate
        threading.Thread(target=bsrv.serve_forever, daemon=True).start()

        ctrl = FakeBackendController(backend_port, bstate)
        mgr = gw.ModelLifecycleManager(
            registry_path=reg_file,
            controller=ctrl,
            state_file=state_file,
            watchdog_interval_s=0.05,
        )
        gsrv = gw.GatewayServer(("127.0.0.1", gw_port), gw.GatewayHandler, mgr, key_file)
        threading.Thread(target=gsrv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{gw_port}"

        try:
            # 1. Auth + zero-load /v1/models + unknown/disabled rejection
            code, _, _ = http_req(base + "/v1/models")
            assert code == 401, f"Expected 401, got {code}"
            code, _, raw = http_req(base + "/v1/models", key=test_key)
            assert code == 200
            mids = [m["id"] for m in json.loads(raw)["data"]]
            assert mids == ["Model-A", "Model-B", "Model-Fail"], f"Unexpected models: {mids}"
            assert bstate.start_calls == [], "GET /v1/models must never load a model!"
            code, _, _ = http_req(base + "/v1/chat/completions", "POST", {"model": "Model-Disabled", "messages": [{"role": "user", "content": "hi"}]}, key=test_key)
            assert code == 404, f"Expected 404 for disabled model, got {code}"
            code, _, _ = http_req(base + "/v1/chat/completions", "POST", {"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]}, key=test_key)
            assert code == 404, f"Expected 404 for unknown model, got {code}"
            print("PASS 1: Auth, zero-load /v1/models, and unknown/disabled model rejection")

            # 2. Two simultaneous users start the same cold model -> exactly ONE launch + alias rewrite
            results = {}

            def req_worker(tag, model_alias):
                c, _, r = http_req(
                    base + "/v1/chat/completions",
                    "POST",
                    {"model": model_alias, "messages": [{"role": "user", "content": f"hello-{tag}"}], "stream": False},
                    key=test_key,
                )
                results[tag] = (c, json.loads(r))

            t1 = threading.Thread(target=req_worker, args=("u1", "Model-A"))
            t2 = threading.Thread(target=req_worker, args=("u2", "alias-a"))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            assert results["u1"][0] == 200 and results["u2"][0] == 200
            assert "from=Model-A-Backend" in results["u1"][1]["choices"][0]["message"]["content"]
            assert "hello-u1" in results["u1"][1]["choices"][0]["message"]["content"]
            assert "hello-u2" in results["u2"][1]["choices"][0]["message"]["content"]
            assert bstate.start_calls == ["Model-A-Backend"], f"Expected 1 coalesced launch, got {bstate.start_calls}"
            print("PASS 2: Coalesced cold start (two users, one launch, alias rewrite)")

            # 3. Active stream lasts beyond idle timeout -> NO unload while active, then auto-unloads after close
            code, _, raw = http_req(
                base + "/v1/chat/completions",
                "POST",
                {"model": "Model-A", "messages": [{"role": "user", "content": "SLOW:0.75"}], "stream": True},
                key=test_key,
            )
            text, done = collect_sse_content(raw)
            assert code == 200 and done and "from=Model-A-Backend" in text, f"Bad SSE: {code} {done} {text!r}"
            assert bstate.stop_calls == [], f"Should not unload during active stream: {bstate.stop_calls}"
            # Now wait past idle_timeout_s (0.45s) for automatic unload
            time.sleep(0.75)
            code, _, st_raw = http_req(base + "/spark/status", key=test_key)
            st_json = json.loads(st_raw)
            assert st_json["state"] == "unloaded" and st_json["active_model"] is None, f"Expected idle unload: {st_json}"
            assert bstate.stop_calls == ["Model-A-Backend"]
            print("PASS 3: Active stream held lease past timeout; idle watchdog unloaded afterward")

            # 4. Fresh request after idle unload cold-starts cleanly
            code, _, raw = http_req(
                base + "/v1/chat/completions",
                "POST",
                {"model": "Model-A", "messages": [{"role": "user", "content": "after-idle"}], "stream": False},
                key=test_key,
            )
            assert code == 200 and "from=Model-A-Backend" in raw
            assert bstate.start_calls == ["Model-A-Backend", "Model-A-Backend"]
            print("PASS 4: Cold restart after idle unload succeeded")

            # 5. Non-interruptive switch: Model B arrives while Model A is streaming -> waits, then switches cleanly
            out_a = {}
            out_b = {}

            def run_a():
                out_a["res"] = http_req(
                    base + "/v1/chat/completions",
                    "POST",
                    {"model": "Model-A", "messages": [{"role": "user", "content": "SLOW:0.5"}], "stream": True},
                    key=test_key,
                )

            def run_b():
                time.sleep(0.1)
                out_b["res"] = http_req(
                    base + "/v1/chat/completions",
                    "POST",
                    {"model": "alias-b", "messages": [{"role": "user", "content": "from-b"}], "stream": False},
                    key=test_key,
                )

            ta = threading.Thread(target=run_a)
            tb = threading.Thread(target=run_b)
            ta.start()
            tb.start()
            ta.join()
            tb.join()
            text_a, done_a = collect_sse_content(out_a["res"][2])
            assert out_a["res"][0] == 200 and done_a and "from=Model-A-Backend" in text_a
            assert out_b["res"][0] == 200 and "from=Model-B-Backend" in out_b["res"][2]
            assert bstate.loaded_model == "Model-B-Backend"
            print("PASS 5: Non-interruptive model switch waited for active stream then switched A -> B")

            # 6. Switch busy timeout returns 429 with Retry-After without disturbing active model
            mgr.switch_wait_timeout_s = 0.25
            out_hold = {}
            out_429 = {}

            def hold_b():
                out_hold["res"] = http_req(
                    base + "/v1/chat/completions",
                    "POST",
                    {"model": "Model-B", "messages": [{"role": "user", "content": "SLOW:0.6"}], "stream": False},
                    key=test_key,
                )

            def try_a():
                time.sleep(0.05)
                out_429["res"] = http_req(
                    base + "/v1/chat/completions",
                    "POST",
                    {"model": "Model-A", "messages": [{"role": "user", "content": "blocked"}], "stream": False},
                    key=test_key,
                )

            th = threading.Thread(target=hold_b)
            t4 = threading.Thread(target=try_a)
            th.start()
            t4.start()
            th.join()
            t4.join()
            assert out_hold["res"][0] == 200
            assert out_429["res"][0] == 429 and "Retry-After" in out_429["res"][1]
            mgr.switch_wait_timeout_s = 2.0
            print("PASS 6: Busy switch rejected cleanly with HTTP 429 + Retry-After")

            # 7. Launch failure (lost peer) cleans up half-started worker and returns 503
            stops_before = len(bstate.stop_calls)
            code, _, raw = http_req(
                base + "/v1/chat/completions",
                "POST",
                {"model": "Model-Fail", "messages": [{"role": "user", "content": "hi"}], "stream": False},
                key=test_key,
            )
            assert code == 503, f"Expected 503 on failed launch, got {code}"
            assert "Model-Fail-Backend" in bstate.stop_calls[stops_before:], "Failed launch must call stop() for cleanup!"
            code, _, st_raw = http_req(base + "/spark/status", key=test_key)
            st_json = json.loads(st_raw)
            assert st_json["state"] == "error" and st_json["active_model"] is None
            print("PASS 7: Launch failure rolled back half-started worker and returned HTTP 503")

            # 8. Responses API fixes: reasoning.effort forwarded + finish_reason=length -> status=incomplete
            code, _, raw = http_req(
                base + "/v1/responses",
                "POST",
                {
                    "model": "Model-A",
                    "input": "TRUNCATE",
                    "reasoning": {"effort": "high"},
                    "max_output_tokens": 16,
                    "stream": False,
                },
                key=test_key,
            )
            assert code == 200
            rj = json.loads(raw)
            assert rj["status"] == "incomplete" and rj["incomplete_details"] == {"reason": "max_output_tokens"}, f"Bad non-stream incomplete: {rj}"
            assert "effort=high" in rj["output"][0]["content"][0]["text"]

            code, _, raw = http_req(
                base + "/v1/responses",
                "POST",
                {
                    "model": "Model-A",
                    "input": "TRUNCATE",
                    "reasoning": {"effort": "max"},
                    "max_output_tokens": 16,
                    "stream": True,
                },
                key=test_key,
            )
            assert code == 200
            assert "event: response.incomplete" in raw and "event: response.completed" not in raw
            assert "effort=max" in raw
            print("PASS 8: /v1/responses forwards reasoning.effort and reports max_output_tokens as incomplete")

            # 9. Universal per-request tool-call trace capture on /spark/recent
            code, _, raw = http_req(
                base + "/v1/chat/completions",
                "POST",
                {
                    "model": "Model-A",
                    "messages": [{"role": "user", "content": "TOOLCALL"}],
                    "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
                    "stream": True,
                },
                key=test_key,
            )
            assert code == 200
            code, _, rraw = http_req(base + "/spark/recent", key=test_key)
            assert code == 200
            recent = json.loads(rraw)["recent"]
            top = recent[0]
            assert top["finish"] == "tool_calls" and top["available_tools"] == ["read_file"]
            assert top["tool_calls"][0]["name"] == "read_file"
            assert "/etc/hosts" in top["tool_calls"][0]["arguments"]
            assert top["prompt"] == 120 and top["cached"] == 60 and top["hit_pct"] == 50.0
            print("PASS 9: /spark/recent captures structured prompt metadata & reassembled tool calls")

            # 10. Live in-flight streaming row + full /spark/trace/<req_id> retrieval
            mid_seen = {}

            def slow_stream():
                http_req(
                    base + "/v1/chat/completions",
                    "POST",
                    {"model": "Model-A", "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "SLOW:0.45"}], "stream": True},
                    key=test_key,
                )

            ts = threading.Thread(target=slow_stream)
            ts.start()
            time.sleep(0.15)
            _, _, rmid = http_req(base + "/spark/recent", key=test_key)
            mid_top = json.loads(rmid)["recent"][0]
            mid_seen["finish"] = mid_top["finish"]
            mid_seen["req_id"] = mid_top["req_id"]
            mid_seen["live_phase"] = mid_top.get("live_phase")
            mid_seen["live_snippet"] = mid_top.get("live_snippet")
            ts.join()

            assert mid_seen["finish"] == "streaming", f"Expected live streaming entry, got {mid_seen}"
            assert mid_seen["live_phase"] in ("prefilling", "writing", "thinking"), f"Bad live_phase: {mid_seen}"
            assert mid_seen["live_snippet"], f"Missing live_snippet: {mid_seen}"
            code, _, traw = http_req(base + f"/spark/trace/{mid_seen['req_id']}", key=test_key)
            assert code == 200
            tr = json.loads(traw)["trace"]
            assert tr["finish"] == "stop" and tr["prompt_full"] == "SLOW:0.45"
            assert len(tr["messages_trace"]) == 2 and tr["messages_trace"][0]["role"] == "system"
            assert "from=Model-A-Backend" in tr["output_text"]
            print("PASS 10: Live in-flight streaming trace + full /spark/trace/<req_id> verified")

            # 11. Symlink path resolution check for spark-gateway.py & spark-switch
            link_bin = os.path.join(tmp, "fake-bin")
            os.makedirs(link_bin, exist_ok=True)
            sw_link = os.path.join(link_bin, "spark-switch")
            os.symlink(os.path.join(TOOLS_DIR, "spark-switch"), sw_link)
            import subprocess
            proc = subprocess.run(
                ["python3", sw_link, "--gateway-url", base, "status"],
                env={**os.environ, "SPARK_KEY_PATH": key_file, "SPARK_MODELS_FILE": reg_file},
                capture_output=True, text=True, timeout=10,
            )
            assert proc.returncode == 0 and "Model-A" in proc.stdout, f"Symlink spark-switch failed: {proc.returncode} {proc.stdout} {proc.stderr}"
            # Also verify default registry discovery via symlink without SPARK_MODELS_FILE
            gw_real_guide = os.path.dirname(os.path.dirname(os.path.realpath(os.path.join(TOOLS_DIR, "spark-gateway.py"))))
            assert gw.GUIDE_DIR == gw_real_guide, f"GUIDE_DIR mismatch: {gw.GUIDE_DIR} != {gw_real_guide}"
            print("PASS 11: Symlink invocation resolves repo realpath cleanly")

            # 12. SystemBackendController pre-flight model_dir validation & external runtime on custom port
            real_ctrl = gw.SystemBackendController(gw.GUIDE_DIR, key_file)
            missing_err = ""
            try:
                real_ctrl.start_and_wait({
                    "id": "Missing-Weights",
                    "backend_model_id": "Missing-Weights",
                    "runtime": "command",
                    "start_cmd": ["true"],
                    "port": free_port(),
                    "model_dir": os.path.join(tmp, "does-not-exist-weights"),
                })
            except RuntimeError as exc:
                missing_err = str(exc)
            assert "Model directory not found" in missing_err, f"Expected pre-flight model_dir error, got: {missing_err!r}"

            # External runtime against running FakeBackendHandler on custom backend_port
            with bstate.lock:
                bstate.loaded_model = "Ext-Custom-Model"
            ext_model = {
                "id": "Ext-Custom-Model",
                "backend_model_id": "Ext-Custom-Model",
                "runtime": "external",
                "host": "127.0.0.1",
                "port": backend_port,
                "no_auth": False,
            }
            real_ctrl.start_and_wait(ext_model)
            real_ctrl.stop(ext_model)  # Must be a clean no-op
            with bstate.lock:
                assert bstate.loaded_model == "Ext-Custom-Model"
            print("PASS 12: Pre-flight model_dir guard + external runtime on custom port verified")

            # 13. /spark/status exposes active_backend_url and model ports for custom-port discovery
            code, _, st_raw = http_req(base + "/spark/status", key=test_key)
            assert code == 200
            st_json = json.loads(st_raw)
            assert st_json.get("active_backend_url") == f"http://127.0.0.1:{backend_port}", f"Bad active_backend_url: {st_json}"
            assert all(m.get("port") == backend_port for m in st_json.get("models", [])), f"Missing port in models: {st_json}"
            print("PASS 13: /spark/status exposes active_backend_url and per-model ports")

            # 14. Repetition loop detector + Anthropic /v1/messages gate (501 when not enabled)
            loop_sample = ("This is a repeated stuck output line 12345.\n") * 7
            assert gw._detect_repetition_loop(loop_sample) is True
            assert gw._detect_repetition_loop("def foo(x):\n    return x + 1\n" * 2) is False
            code, _, _ = http_req(
                base + "/v1/messages",
                "POST",
                {"model": "Model-A", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
                key=test_key,
            )
            assert code == 501, f"Expected 501 for /v1/messages when not enabled, got {code}"
            print("PASS 14: Repetition loop guard + Anthropic /v1/messages capability gate verified")

            # 15. /spark/env requires Bearer auth, returns host/runtime/drift schema, and /spark/cluster-mem includes env_summary
            code_u, _, _ = http_req(base + "/spark/env")
            assert code_u == 401, f"Expected 401 on unauthenticated /spark/env, got {code_u}"
            code_e, _, raw_e = http_req(base + "/spark/env", key=test_key)
            assert code_e == 200, f"Expected 200 from /spark/env, got {code_e}"
            env_obj = json.loads(raw_e)
            assert isinstance(env_obj.get("nodes"), dict) and isinstance(env_obj.get("runtimes"), list)
            assert isinstance(env_obj.get("summary"), dict) and isinstance(env_obj.get("drift"), list)
            code_m, _, raw_m = http_req(base + "/spark/cluster-mem", key=test_key)
            cm_obj = json.loads(raw_m)
            assert code_m == 200 and isinstance(cm_obj.get("env_summary"), dict) and isinstance(cm_obj.get("s1_cpu"), dict) and isinstance(cm_obj.get("s2_cpu"), dict)
            print("PASS 15: /spark/env auth + stack schema & /spark/cluster-mem env_summary verified")

            print("PASS all fake-worker gateway acceptance tests (15/15).")
        finally:
            mgr.shutdown()
            gsrv.shutdown()
            bsrv.shutdown()


if __name__ == "__main__":
    main()
