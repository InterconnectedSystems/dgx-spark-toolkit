#!/usr/bin/env python3
"""DGX Spark Local Multi-Model Switcher & On-Demand Gateway (127.0.0.1:4000).

Implements the SWITCHING.md gateway contract:
- Zero-load GET /v1/models listing approved models from tools/models.json
- Serialized admission controller with single-writer lifecycle lock & state persistence
- Request coalescing for simultaneous cold starts (one launch, shared wait)
- Active lease tracking through full SSE streaming, tool calls, and cancellation
- Non-interruptive switching (waits for active leases before draining/stopping)
- Automatic idle unload watchdog (configurable timeout, default paused until WebUI cutover)
- Full OpenAI Chat Completions (/v1/chat/completions) SSE passthrough AND
  Responses API (/v1/responses) translation with reasoning_effort + incomplete-length support
- Telemetry endpoints (/spark/status, /spark/recent, /spark/cluster-mem) and
  operator control endpoints (/spark/switch, /spark/unload, /spark/config, /spark/reload)
"""
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid

GUIDE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOCAL_REG = os.path.join(GUIDE_DIR, "gateway", "models.json")
_EXAMPLE_REG = os.path.join(GUIDE_DIR, "gateway", "models.example.json")
DEFAULT_REGISTRY = _LOCAL_REG if os.path.exists(_LOCAL_REG) else _EXAMPLE_REG
DEFAULT_STATE_FILE = os.path.expanduser("~/.local/state/spark-gateway/state.json")
DEFAULT_KEY_PATH = os.path.expanduser("~/.config/spark-local/inference.key")
PEER_MEM_URL = os.environ.get("PEER_MEM_URL", "http://10.77.0.2:4001/mem")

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
    r"SpecDecoding metrics:\s+Mean acceptance length:\s+(?P<mean_a>[0-9.]+),"
)


def _utc_hms_to_local(md: str, hms: str) -> str:
    try:
        from datetime import datetime, timezone
        yr = datetime.now(timezone.utc).year
        dt = datetime.strptime(f"{yr}-{md} {hms}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime("%H:%M:%S")
    except Exception:
        return hms


class GatewayError(Exception):
    def __init__(self, status: int, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after


class ModelNotFoundError(GatewayError):
    def __init__(self, name: str):
        super().__init__(404, f"Model '{name}' is not in the approved enabled catalog.")


class SwitchBusyError(GatewayError):
    def __init__(self, message: str, retry_after: int = 15):
        super().__init__(429, message, retry_after=retry_after)


class TooManyWaitingError(GatewayError):
    def __init__(self, limit: int):
        super().__init__(429, f"Gateway switch queue limit ({limit}) reached; retry shortly.", retry_after=15)


class BackendUnavailableError(GatewayError):
    def __init__(self, message: str):
        super().__init__(503, message)


def read_api_key(key_path: str) -> str:
    try:
        with open(key_path, "r", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _read_local_mem() -> dict:
    info = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for ln in fh:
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


def _collect_cluster_mem() -> dict:
    s1 = _read_local_mem()
    s2 = None
    s2_gpu = {}
    try:
        with urllib.request.urlopen(PEER_MEM_URL, timeout=0.8) as r:
            d = json.loads(r.read().decode("utf-8"))
            s2 = d.get("memory")
            s2_gpu = d.get("gpu") or {}
    except Exception:
        s2 = None

    nodes = [s1] + ([s2] if s2 else [])
    tot = round(sum(n["total_gib"] for n in nodes), 2)
    used = round(sum(n["used_gib"] for n in nodes), 2)
    avail = round(sum(n["avail_gib"] for n in nodes), 2)
    st = round(sum(n["swap_total_gib"] for n in nodes), 2)
    su = round(sum(n["swap_used_gib"] for n in nodes), 2)
    return {
        "node_count": len(nodes),
        "s1": s1,
        "s2": s2,
        "s2_gpu": s2_gpu,
        "combined": {
            "total_gib": tot,
            "used_gib": used,
            "avail_gib": avail,
            "used_pct": round((used / tot * 100.0) if tot else 0.0, 1),
            "swap_total_gib": st,
            "swap_used_gib": su,
            "swap_pct": round((su / st * 100.0) if st else 0.0, 1),
        },
    }


class SystemBackendController:
    """Executes approved named backend start/stop commands on Spark 1/Spark 2."""

    def __init__(self, guide_dir: str, key_path: str, backend_host: str = "127.0.0.1"):
        self.guide_dir = guide_dir
        self.key_path = key_path
        self.backend_host = backend_host

    def backend_url(self, model: dict) -> str:
        return f"http://{self.backend_host}:{int(model.get('port', 8000))}"

    def probe_loaded_models(self, port: int = 8000) -> list[str]:
        key = read_api_key(self.key_path)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        req = urllib.request.Request(f"http://{self.backend_host}:{port}/v1/models", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if resp.status != 200:
                    return []
                data = json.loads(resp.read().decode("utf-8"))
                return [item.get("id", "") for item in (data.get("data") or []) if item.get("id")]
        except Exception:
            return []

    def is_port_free(self, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            return s.connect_ex((self.backend_host, port)) != 0

    def _run_cmd(self, cmd: list[str], timeout: float = 180.0) -> tuple[int, str]:
        proc = subprocess.run(
            cmd,
            cwd=self.guide_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, (proc.stdout or "").strip()

    def stop(self, model: dict) -> None:
        rt = model.get("runtime")
        port = int(model.get("port", 8000))
        if rt == "warpgrid-deepseek":
            self._run_cmd(["bash", os.path.join(self.guide_dir, "cluster", "warpgrid-model.sh"), "stop"], timeout=150.0)
        elif rt == "vllm-glm53":
            self._run_cmd(["bash", os.path.join(self.guide_dir, "cluster", "dual-vllm.sh"), "stop"], timeout=90.0)
        elif rt in ("warpgrid-tp1", "warpgrid-tp2"):
            self._run_cmd(["bash", os.path.join(self.guide_dir, "cluster", "warpgrid-model.sh"), "stop"], timeout=120.0)

        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if self.is_port_free(port):
                return
            time.sleep(0.5)
        raise RuntimeError(f"Port {port} remained busy after stopping {model['id']}")

    def _docker_container_status(self, name: str) -> tuple[str, str]:
        """Return (status, tail_log) for a local Docker container (empty if unknown)."""
        cmd = f"docker inspect -f '{{{{.State.Status}}}}:{{{{.State.ExitCode}}}}' {name} 2>/dev/null || true"
        rc, out = self._run_cmd(["sg", "docker", "-c", cmd], timeout=10.0)
        st = out.strip().splitlines()[-1] if out.strip() else ""
        if st.startswith("exited:") or st.startswith("dead:"):
            _, log_out = self._run_cmd(["sg", "docker", "-c", f"docker logs --tail 25 {name} 2>&1 || true"], timeout=10.0)
            return st, log_out
        return st, ""

    def start_and_wait(self, model: dict) -> None:
        rt = model.get("runtime")
        port = int(model.get("port", 8000))
        expected_id = model["backend_model_id"]
        timeout_s = float(model.get("startup_timeout_s", 360))

        if rt == "warpgrid-deepseek":
            rc, out = self._run_cmd(["bash", os.path.join(self.guide_dir, "cluster", "warpgrid-model.sh"), "start", model["id"]], timeout=60.0)
        elif rt == "vllm-glm53":
            rc, out = self._run_cmd(["bash", os.path.join(self.guide_dir, "cluster", "dual-vllm.sh"), "start"], timeout=120.0)
        elif rt in ("warpgrid-tp1", "warpgrid-tp2"):
            rc, out = self._run_cmd(
                ["bash", os.path.join(self.guide_dir, "cluster", "warpgrid-model.sh"), "start", model["id"]],
                timeout=60.0,
            )
        else:
            raise RuntimeError(f"Unsupported runtime: {rt}")

        if rc != 0:
            tail = out.splitlines()[-1] if out else f"exit {rc}"
            raise RuntimeError(f"Failed to launch {model['id']}: {tail}")

        deadline = time.monotonic() + timeout_s
        checks = 0
        while time.monotonic() < deadline:
            loaded = self.probe_loaded_models(port=port)
            if expected_id in loaded or (loaded and model["id"] in loaded):
                return
            checks += 1
            if rt == "vllm-glm53" and checks % 3 == 0:
                st, log_tail = self._docker_container_status("vllm-glm53-fp4")
                if st.startswith("exited:") or st.startswith("dead:"):
                    last_lines = " | ".join(ln.strip() for ln in log_tail.splitlines()[-5:] if ln.strip())
                    raise RuntimeError(f"vllm-glm53-fp4 {st}: {last_lines or 'check ~/.local/state/spark-gateway/last-vllm-s1.log'}")
            time.sleep(2.0)
        raise RuntimeError(f"Timed out after {int(timeout_s)}s waiting for {model['id']} on 127.0.0.1:{port} (logs saved in ~/.local/state/spark-gateway/last-vllm-s1.log)")


class ModelLifecycleManager:
    """Single-writer admission controller, lease tracker, and idle-unload watchdog."""

    def __init__(
        self,
        registry_path: str,
        controller,
        state_file: str = DEFAULT_STATE_FILE,
        idle_timeout_override: float | None = None,
        watchdog_interval_s: float = 5.0,
    ):
        self.registry_path = registry_path
        self.controller = controller
        self.state_file = state_file
        self.watchdog_interval_s = watchdog_interval_s

        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self.models_by_id: dict[str, dict] = {}
        self.alias_map: dict[str, str] = {}
        self.switch_wait_timeout_s: float = 120.0
        self.max_waiting_requests: int = 8
        self.idle_timeout_s: float = 0.0

        self.active_model_id: str | None = None
        self.target_model_id: str | None = None
        self.state: str = "unloaded"
        self.generation: int = 0
        self.active_leases: dict[str, dict] = {}
        self.waiting_count: int = 0
        self.last_activity: float = time.monotonic()
        self.last_transition_ts: float = time.time()
        self.last_error: str | None = None
        self.recent_requests: deque[dict] = deque(maxlen=40)

        self.reload_registry(initial_idle_override=idle_timeout_override)
        self.reconcile_startup()
        self._watchdog = threading.Thread(target=self._idle_loop, name="spark-idle-watchdog", daemon=True)
        self._watchdog.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()

    def reload_registry(self, initial_idle_override: float | None = None) -> None:
        with open(self.registry_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        models_by_id = {}
        alias_map = {}
        for m in cfg.get("models", []):
            mid = m["id"]
            models_by_id[mid] = m
            for alias in [mid, m.get("backend_model_id", "")] + list(m.get("aliases", [])):
                if alias:
                    alias_map[alias] = mid
                    alias_map[alias.lower()] = mid
        with self._cond:
            self.models_by_id = models_by_id
            self.alias_map = alias_map
            self.switch_wait_timeout_s = float(cfg.get("switch_wait_timeout_s", 120.0))
            self.max_waiting_requests = int(cfg.get("max_waiting_requests", 8))
            if initial_idle_override is not None:
                self.idle_timeout_s = max(0.0, float(initial_idle_override))
            elif self.generation == 0:
                self.idle_timeout_s = max(0.0, float(cfg.get("default_idle_timeout_s", 0.0)))
            self._save_state_locked()

    def reconcile_startup(self) -> None:
        """Detect any already-running model on port 8000 without interrupting it."""
        ports = sorted({int(m.get("port", 8000)) for m in self.models_by_id.values()})
        for port in ports:
            loaded = self.controller.probe_loaded_models(port=port)
            for advertised in loaded:
                mid = self.alias_map.get(advertised) or self.alias_map.get(advertised.lower())
                if mid and mid in self.models_by_id:
                    with self._cond:
                        self.active_model_id = mid
                        self.state = "loaded"
                        self.last_activity = time.monotonic()
                        self.last_transition_ts = time.time()
                        self.generation += 1
                        self._save_state_locked()
                    return

    def resolve_model(self, name: str, require_enabled: bool = True) -> dict:
        if not isinstance(name, str) or not name.strip():
            raise ModelNotFoundError(str(name))
        with self._cond:
            mid = self.alias_map.get(name) or self.alias_map.get(name.lower())
            if not mid or mid not in self.models_by_id:
                raise ModelNotFoundError(name)
            m = dict(self.models_by_id[mid])
            if require_enabled and not m.get("enabled", False):
                raise ModelNotFoundError(name)
            return m

    def list_enabled_models(self) -> list[dict]:
        with self._cond:
            now = int(time.time())
            items = []
            for m in self.models_by_id.values():
                if not m.get("enabled", False):
                    continue
                if self.active_model_id == m["id"] and self.state == "loaded":
                    mstate = "loaded"
                elif self.target_model_id == m["id"] and self.state == "loading":
                    mstate = "loading"
                elif self.active_model_id == m["id"] and self.state == "draining":
                    mstate = "draining"
                else:
                    mstate = "unloaded"
                items.append({
                    "id": m["id"],
                    "object": "model",
                    "created": now,
                    "owned_by": f"spark-cluster:{m.get('runtime', 'local')}",
                    "spark_state": mstate,
                    "context_length": m.get("context_length"),
                    "nodes": m.get("nodes", []),
                    "verified_live": bool(m.get("verified_live", False)),
                    "aliases": m.get("aliases", []),
                    "description": m.get("description", ""),
                })
            return items

    def snapshot_status(self) -> dict:
        with self._cond:
            idle_elapsed = max(0.0, time.monotonic() - self.last_activity)
            idle_remaining = None
            if self.idle_timeout_s > 0 and self.state == "loaded" and not self.active_leases:
                idle_remaining = round(max(0.0, self.idle_timeout_s - idle_elapsed), 1)
            return {
                "state": self.state,
                "active_model": self.active_model_id,
                "target_model": self.target_model_id,
                "generation": self.generation,
                "active_leases": len(self.active_leases),
                "waiting_requests": self.waiting_count,
                "idle_timeout_s": self.idle_timeout_s,
                "idle_elapsed_s": round(idle_elapsed, 1),
                "idle_remaining_s": idle_remaining,
                "last_error": self.last_error,
                "last_transition_ts": self.last_transition_ts,
                "models": self.list_enabled_models(),
            }

    def set_idle_timeout(self, timeout_s: float) -> dict:
        with self._cond:
            self.idle_timeout_s = max(0.0, float(timeout_s))
            self.last_activity = time.monotonic()
            self._save_state_locked()
            self._cond.notify_all()
        return self.snapshot_status()

    def _save_state_locked(self) -> None:
        if not self.state_file:
            return
        try:
            os.makedirs(os.path.dirname(self.state_file), mode=0o700, exist_ok=True)
            payload = {
                "state": self.state,
                "active_model": self.active_model_id,
                "target_model": self.target_model_id,
                "generation": self.generation,
                "active_leases": len(self.active_leases),
                "idle_timeout_s": self.idle_timeout_s,
                "last_error": self.last_error,
                "updated_at": time.time(),
            }
            tmp = f"{self.state_file}.tmp.{os.getpid()}"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, self.state_file)
        except OSError:
            pass

    def acquire_lease(self, requested_name: str, endpoint: str = "chat") -> tuple[str, dict]:
        target = self.resolve_model(requested_name, require_enabled=True)
        target_id = target["id"]
        lease_id = f"lease_{uuid.uuid4().hex[:12]}"

        with self._cond:
            # Fast path: resident model matches requested model
            if self.state == "loaded" and self.active_model_id == target_id:
                self.active_leases[lease_id] = {
                    "model_id": target_id,
                    "endpoint": endpoint,
                    "started_at": time.monotonic(),
                }
                self._save_state_locked()
                return lease_id, target

            if self.waiting_count >= self.max_waiting_requests:
                raise TooManyWaitingError(self.max_waiting_requests)

            self.waiting_count += 1
            wait_deadline = time.monotonic() + self.switch_wait_timeout_s
            try:
                while True:
                    # Ready for us!
                    if self.state == "loaded" and self.active_model_id == target_id:
                        self.active_leases[lease_id] = {
                            "model_id": target_id,
                            "endpoint": endpoint,
                            "started_at": time.monotonic(),
                        }
                        self._save_state_locked()
                        return lease_id, target

                    # Coalesce with an in-progress startup for the same target
                    if self.state == "loading" and self.target_model_id == target_id:
                        start_gen = self.generation
                        self._cond.wait(timeout=max(1.0, float(target.get("startup_timeout_s", 360))))
                        if self.state == "loaded" and self.active_model_id == target_id:
                            continue
                        if self.generation != start_gen and self.state in ("error", "unloaded"):
                            raise BackendUnavailableError(self.last_error or f"Failed to load {target_id}")
                        continue

                    # Another startup or drain is in flight; wait cleanly
                    if self.state in ("loading", "draining"):
                        rem = wait_deadline - time.monotonic()
                        if rem <= 0:
                            raise SwitchBusyError(f"Gateway busy transitioning ({self.state}); retry shortly.")
                        self._cond.wait(timeout=min(rem, 5.0))
                        continue

                    # Different model is loaded: never interrupt active leases
                    if self.state == "loaded" and self.active_model_id != target_id:
                        if self.active_leases:
                            rem = wait_deadline - time.monotonic()
                            if rem <= 0:
                                raise SwitchBusyError(
                                    f"Cannot switch to {target_id}: {self.active_model_id} has "
                                    f"{len(self.active_leases)} active request(s)."
                                )
                            self._cond.wait(timeout=min(rem, 2.0))
                            continue

                        # Zero active leases on current model -> drain and stop cleanly
                        old_model = self.models_by_id[self.active_model_id]
                        self.state = "draining"
                        self.generation += 1
                        self.last_transition_ts = time.time()
                        self._save_state_locked()
                        self._cond.notify_all()

                        self._cond.release()
                        stop_err = None
                        try:
                            self.controller.stop(old_model)
                        except Exception as exc:
                            stop_err = str(exc)
                        finally:
                            self._cond.acquire()

                        if stop_err:
                            self.state = "error"
                            self.last_error = f"Stop failed for {old_model['id']}: {stop_err}"
                            self.generation += 1
                            self._save_state_locked()
                            self._cond.notify_all()
                            raise BackendUnavailableError(self.last_error)

                        self.active_model_id = None
                        self.state = "unloaded"
                        self.generation += 1
                        self.last_transition_ts = time.time()
                        self._save_state_locked()
                        self._cond.notify_all()
                        continue

                    # Unloaded or previous error -> we are the elected launcher for target_id
                    if self.state in ("unloaded", "error"):
                        self.state = "loading"
                        self.target_model_id = target_id
                        self.last_error = None
                        self.generation += 1
                        self.last_transition_ts = time.time()
                        self._save_state_locked()
                        self._cond.notify_all()

                        self._cond.release()
                        start_err = None
                        try:
                            self.controller.start_and_wait(target)
                        except Exception as exc:
                            start_err = str(exc)
                            # Always clean up any half-started worker/coordinator
                            try:
                                self.controller.stop(target)
                            except Exception:
                                pass
                        finally:
                            self._cond.acquire()

                        if start_err:
                            self.active_model_id = None
                            self.target_model_id = None
                            self.state = "error"
                            self.last_error = start_err
                            self.generation += 1
                            self.last_transition_ts = time.time()
                            self._save_state_locked()
                            self._cond.notify_all()
                            raise BackendUnavailableError(start_err)

                        self.active_model_id = target_id
                        self.target_model_id = None
                        self.state = "loaded"
                        self.last_activity = time.monotonic()
                        self.last_transition_ts = time.time()
                        self.last_error = None
                        self.generation += 1
                        self.active_leases[lease_id] = {
                            "model_id": target_id,
                            "endpoint": endpoint,
                            "started_at": time.monotonic(),
                        }
                        self._save_state_locked()
                        self._cond.notify_all()
                        return lease_id, target
            finally:
                self.waiting_count = max(0, self.waiting_count - 1)
                self._cond.notify_all()

    def record_request(self, entry: dict) -> None:
        with self._cond:
            self.recent_requests.appendleft(entry)

    def get_recent_requests(self, limit: int = 12) -> list[dict]:
        now_m = time.monotonic()
        with self._cond:
            items = list(self.recent_requests)[:limit]
        # Keep polled /spark/recent lightweight; full text served via /spark/trace/<req_id>
        compact = []
        for r in items:
            c = {k: v for k, v in r.items() if k not in ("messages_trace", "prompt_full", "reasoning_text", "output_text", "_t0")}
            if c.get("finish") == "streaming" and r.get("_t0"):
                c["total_s"] = round(max(0.0, now_m - float(r["_t0"])), 1)
            compact.append(c)
        return compact

    def get_trace_by_id(self, req_id: str) -> dict | None:
        with self._cond:
            for r in self.recent_requests:
                if r.get("req_id") == req_id:
                    return {k: v for k, v in r.items() if k != "_t0"}
        return None

    def release_lease(self, lease_id: str) -> None:
        with self._cond:
            if lease_id in self.active_leases:
                del self.active_leases[lease_id]
            self.last_activity = time.monotonic()
            self._save_state_locked()
            self._cond.notify_all()

    def switch_to(self, requested_name: str, wait: bool = True) -> dict:
        self.resolve_model(requested_name, require_enabled=True)
        if not wait:
            def _bg():
                try:
                    lid, _ = self.acquire_lease(requested_name, endpoint="switch")
                    self.release_lease(lid)
                except Exception:
                    pass
            threading.Thread(target=_bg, daemon=True).start()
            return self.snapshot_status()
        lid, _ = self.acquire_lease(requested_name, endpoint="switch")
        self.release_lease(lid)
        return self.snapshot_status()

    def unload(self, force: bool = False) -> dict:
        with self._cond:
            if self.state == "unloaded" or not self.active_model_id:
                return self.snapshot_status()
            if self.state in ("loading", "draining"):
                raise SwitchBusyError(f"Gateway is currently {self.state}; retry shortly.")
            if self.active_leases and not force:
                raise GatewayError(
                    409,
                    f"Cannot unload {self.active_model_id}: {len(self.active_leases)} active lease(s).",
                )
            old_model = self.models_by_id[self.active_model_id]
            self.state = "draining"
            self.generation += 1
            self.last_transition_ts = time.time()
            self._save_state_locked()
            self._cond.notify_all()

            self._cond.release()
            stop_err = None
            try:
                self.controller.stop(old_model)
            except Exception as exc:
                stop_err = str(exc)
            finally:
                self._cond.acquire()

            if stop_err:
                self.state = "error"
                self.last_error = f"Unload failed for {old_model['id']}: {stop_err}"
                self.generation += 1
                self._save_state_locked()
                self._cond.notify_all()
                raise BackendUnavailableError(self.last_error)

            self.active_model_id = None
            self.state = "unloaded"
            self.generation += 1
            self.last_transition_ts = time.time()
            self._save_state_locked()
            self._cond.notify_all()
            return self.snapshot_status()

    def _idle_loop(self) -> None:
        while not self._stop_event.wait(self.watchdog_interval_s):
            old_model = None
            with self._cond:
                if (
                    self.idle_timeout_s > 0
                    and self.state == "loaded"
                    and self.active_model_id is not None
                    and not self.active_leases
                    and self.waiting_count == 0
                    and (time.monotonic() - self.last_activity) >= self.idle_timeout_s
                ):
                    old_model = self.models_by_id[self.active_model_id]
                    self.state = "draining"
                    self.generation += 1
                    self.last_transition_ts = time.time()
                    self._save_state_locked()
                    self._cond.notify_all()

            if old_model is None:
                continue

            stop_err = None
            try:
                self.controller.stop(old_model)
            except Exception as exc:
                stop_err = str(exc)

            with self._cond:
                if stop_err:
                    self.state = "error"
                    self.last_error = f"Idle unload failed for {old_model['id']}: {stop_err}"
                else:
                    self.active_model_id = None
                    self.state = "unloaded"
                    self.last_error = None
                self.generation += 1
                self.last_transition_ts = time.time()
                self._save_state_locked()
                self._cond.notify_all()


# ---------- Responses API Translation (with reasoning_effort & incomplete-length fixes) ----------

def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                t = part.get("type")
                if t in ("input_text", "output_text", "text", "summary_text"):
                    parts.append(part.get("text") or "")
        return "".join(parts)
    return ""


def translate_responses_request(req: dict, target_model_id: str) -> dict:
    messages = []
    instructions = req.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    inp = req.get("input")
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        pending_tool_calls = []

        def flush_tool_calls():
            nonlocal pending_tool_calls
            if pending_tool_calls:
                messages.append({"role": "assistant", "content": None, "tool_calls": pending_tool_calls})
                pending_tool_calls = []

        for item in inp:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call":
                call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                args = item.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args or {})
                pending_tool_calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": item.get("name", ""), "arguments": args},
                })
                continue

            flush_tool_calls()

            if itype == "function_call_output":
                call_id = item.get("call_id") or item.get("id") or ""
                out = item.get("output")
                if not isinstance(out, str):
                    out = extract_text(out) if isinstance(out, list) else json.dumps(out)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": out})
            elif itype == "message" or ("role" in item and itype is None):
                role = item.get("role", "user")
                if role == "developer":
                    role = "system"
                text = extract_text(item.get("content"))
                if role in ("system", "user", "assistant"):
                    messages.append({"role": role, "content": text})
            elif itype == "reasoning":
                continue
        flush_tool_calls()

    chat_req = {
        "model": target_model_id,
        "messages": messages or [{"role": "user", "content": ""}],
        "stream": bool(req.get("stream", False)),
    }
    if req.get("temperature") is not None:
        chat_req["temperature"] = req["temperature"]
    if req.get("top_p") is not None:
        chat_req["top_p"] = req["top_p"]
    if req.get("max_output_tokens") is not None:
        chat_req["max_tokens"] = req["max_output_tokens"]

    # Forward reasoning effort (fixes MEMORY.md bridge gap)
    reasoning = req.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort"):
        chat_req["reasoning_effort"] = reasoning["effort"]
    elif req.get("reasoning_effort"):
        chat_req["reasoning_effort"] = req["reasoning_effort"]

    chat_tools = []
    for t in req.get("tools") or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and t.get("name"):
            fn = {
                "name": t["name"],
                "description": t.get("description") or "",
                "parameters": t.get("parameters") or {"type": "object", "properties": {}},
            }
            chat_tools.append({"type": "function", "function": fn})
    if chat_tools:
        chat_req["tools"] = chat_tools
        tc = req.get("tool_choice")
        if tc in ("auto", "none", "required"):
            chat_req["tool_choice"] = tc
        elif isinstance(tc, dict) and tc.get("type") == "function" and tc.get("name"):
            chat_req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}

    return chat_req


def build_response_obj(
    resp_id: str,
    model: str,
    created: int,
    status: str,
    output: list,
    usage: dict | None = None,
    incomplete_reason: str | None = None,
) -> dict:
    obj = {
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": status,
        "error": None,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "model": model,
        "output": output,
    }
    if usage:
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        obj["usage"] = {
            "input_tokens": in_tok,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens": out_tok,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": in_tok + out_tok,
        }
    return obj


def _extract_prompt_meta(chat_req: dict, endpoint: str) -> dict:
    """Extract structured in-RAM prompt metadata & bounded full turns (never persisted to disk)."""
    msgs = chat_req.get("messages") or []
    roles: dict[str, int] = {}
    last_user = ""
    est_chars = 0
    messages_trace: list[dict] = []
    trace_budget = 32768
    for m in msgs:
        if not isinstance(m, dict):
            continue
        r = str(m.get("role") or "unknown")
        roles[r] = roles.get(r, 0) + 1
        txt = extract_text(m.get("content"))
        est_chars += len(txt)
        if r == "user" and txt.strip():
            last_user = txt.strip()
        msg_tcalls = []
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                args = str(fn.get("arguments") or "")
                est_chars += len(args)
                msg_tcalls.append({"id": tc.get("id") or "", "name": fn.get("name") or "", "arguments": args[:4096]})
        if trace_budget > 0:
            clip = txt[:6000] + ("...[truncated]" if len(txt) > 6000 else "")
            if len(clip) > trace_budget:
                clip = clip[:trace_budget] + "...[budget cap]"
            trace_budget = max(0, trace_budget - len(clip))
            tentry: dict = {"role": r, "content": clip}
            if m.get("tool_call_id"):
                tentry["tool_call_id"] = str(m["tool_call_id"])
            if m.get("name"):
                tentry["name"] = str(m["name"])
            if msg_tcalls:
                tentry["tool_calls"] = msg_tcalls
            messages_trace.append(tentry)

    avail_tools: list[str] = []
    for t in chat_req.get("tools") or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name") or t.get("type") or ""
        if name:
            avail_tools.append(str(name))
            est_chars += len(json.dumps(t))

    prompt_full = last_user[:16384] + ("...[truncated]" if len(last_user) > 16384 else "")
    preview = re.sub(r"\s+", " ", last_user).strip()
    if len(preview) > 240:
        preview = preview[:237] + "..."

    params = {}
    for k in ("temperature", "top_p", "max_tokens", "reasoning_effort", "stream"):
        if chat_req.get(k) is not None:
            params[k] = chat_req[k]

    return {
        "req_id": f"req_{uuid.uuid4().hex[:8]}",
        "endpoint": endpoint,
        "turns": len(msgs),
        "roles": roles,
        "tools": len(avail_tools),
        "available_tools": avail_tools[:50],
        "prompt_preview": preview,
        "prompt_full": prompt_full,
        "messages_trace": messages_trace[-24:],
        "est_prompt_tok": est_chars // 4,
        "params": params,
    }


def _format_tool_calls_list(raw_calls: list[dict]) -> list[dict]:
    out = []
    for tc in raw_calls[:25]:
        args = str(tc.get("arguments") or "")
        if len(args) > 16384:
            args = args[:16381] + "..."
        out.append({
            "id": str(tc.get("id") or ""),
            "name": str(tc.get("name") or "unknown"),
            "arguments": args,
        })
    return out


def _rolling_snippet(text: str, max_len: int = 140) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_len:
        return clean
    return "…" + clean[-(max_len - 1):]


def _make_live_entry(target_id: str, pmeta: dict) -> dict:
    topic = (pmeta.get("prompt_preview") or "").strip()
    if len(topic) > 85:
        topic = topic[:82] + "…"
    return {
        "_t0": time.monotonic(),
        "time": time.strftime("%H:%M:%S"),
        "slot": 0,
        "model": target_id,
        "req_id": pmeta["req_id"],
        "endpoint": pmeta["endpoint"],
        "turns": pmeta["turns"],
        "roles": pmeta["roles"],
        "tools": pmeta["tools"],
        "available_tools": pmeta["available_tools"],
        "prompt_preview": pmeta["prompt_preview"],
        "prompt_topic": topic,
        "prompt_full": pmeta["prompt_full"],
        "messages_trace": pmeta["messages_trace"],
        "output_preview": "",
        "reasoning_text": "",
        "output_text": "",
        "reasoning_chars": 0,
        "output_chars": 0,
        "tool_calls": [],
        "live_phase": "prefilling",
        "live_tool": "",
        "live_snippet": topic or "(prefilling prompt)",
        "params": pmeta["params"],
        "prompt": pmeta["est_prompt_tok"],
        "cached": 0,
        "hit_pct": 0.0,
        "gen": 0,
        "ttft_ms": 0.0,
        "total_s": 0.0,
        "prefill_tps": 0.0,
        "tps": 0.0,
        "mean_a": 0.0,
        "finish": "streaming",
    }


class GatewayServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_cls, manager: ModelLifecycleManager, key_path: str):
        self.manager = manager
        self.key_path = key_path
        super().__init__(server_address, handler_cls)


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, payload: dict, extra_headers: dict | None = None):
        raw = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_json(self, exc: GatewayError):
        extra = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        self._send_json(exc.status, {"error": {"message": exc.message, "code": exc.status}}, extra_headers=extra)

    def _require_auth(self) -> bool:
        expected = read_api_key(self.server.key_path)
        if not expected:
            self._send_json(500, {"error": {"message": "Gateway key missing"}})
            return False
        supplied = self.headers.get("Authorization") or ""
        if supplied.startswith("Bearer "):
            token = supplied[7:].strip()
        else:
            token = (self.headers.get("x-api-key") or "").strip()
        if not token or not hmac.compare_digest(token, expected):
            self._send_json(401, {"error": {"message": "Unauthorized"}})
            return False
        return True

    def _backend_headers(self) -> dict:
        key = read_api_key(self.server.key_path)
        hdrs = {"Content-Type": "application/json"}
        if key:
            hdrs["Authorization"] = f"Bearer {key}"
        return hdrs

    def _read_json_body(self) -> dict | None:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": {"message": "Invalid JSON body"}})
            return None

    def _discover_running_container(self) -> str | None:
        for cmd in (
            ["docker", "ps", "--format", "{{.Names}}"],
            ["sg", "docker", "-c", "docker ps --format '{{.Names}}'"],
        ):
            try:
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=1.5)
                if proc.returncode == 0:
                    for name in proc.stdout.splitlines():
                        n = name.strip()
                        if n and any(tok in n.lower() for tok in ("vllm", "llama", "sglang", "ollama")):
                            return n
                    return None
            except Exception:
                continue
        return None

    def _recent_warpgrid_requests(self) -> list[dict]:
        mgr: ModelLifecycleManager = self.server.manager
        # 1. Universal gateway-recorded requests (works for vLLM, WarpGrid, llama.cpp, SGLang, any model)
        gw_recent = mgr.get_recent_requests(12)
        if gw_recent:
            return gw_recent

        # 2. Fallback: active inference container logs (vLLM, etc.)
        ctr = self._discover_running_container()
        if ctr:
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
            if out:
                rows = []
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
                if rows:
                    return rows[-12:][::-1]

        # 3. Fallback: WarpGrid systemd journal units
        reqs = []
        for unit in ("deepseek-tp", "warpgrid-model"):
            try:
                out = subprocess.check_output(
                    ["journalctl", "--user", "-u", unit, "-n", "60", "--no-pager"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
                for ln in out.splitlines():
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
        return reqs[-12:][::-1]

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        mgr: ModelLifecycleManager = self.server.manager

        if path == "/health":
            snap = mgr.snapshot_status()
            self._send_json(200, {
                "status": "ok",
                "gateway": "spark-gateway",
                "state": snap["state"],
                "active_model": snap["active_model"],
                "active_leases": snap["active_leases"],
            })
            return

        if not self._require_auth():
            return

        if path == "/v1/models":
            self._send_json(200, {"object": "list", "data": mgr.list_enabled_models()})
            return

        if path == "/spark/status":
            self._send_json(200, mgr.snapshot_status())
            return

        if path == "/spark/cluster-mem":
            self._send_json(200, _collect_cluster_mem())
            return

        if path == "/spark/recent":
            self._send_json(200, {"recent": self._recent_warpgrid_requests()})
            return

        if path.startswith("/spark/trace/"):
            rid = path[len("/spark/trace/"):].strip("/")
            tr = mgr.get_trace_by_id(rid)
            if not tr:
                self._send_json(404, {"error": {"message": f"Trace {rid} not found"}})
            else:
                self._send_json(200, {"trace": tr})
            return

        if path == "/metrics":
            snap = mgr.snapshot_status()
            active = snap.get("active_model")
            if not active or active not in mgr.models_by_id:
                self._send_json(503, {"error": {"message": "No active backend loaded"}})
                return
            url = mgr.controller.backend_url(mgr.models_by_id[active]) + "/metrics"
            try:
                req = urllib.request.Request(url, headers=self._backend_headers(), method="GET")
                with urllib.request.urlopen(req, timeout=3.0) as up:
                    raw = up.read()
                    self.send_response(up.status)
                    self.send_header("Content-Type", up.headers.get("Content-Type", "text/plain; charset=utf-8"))
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
            except Exception as exc:
                self._send_json(502, {"error": {"message": f"Metrics upstream error: {exc}"}})
            return

        self._send_json(404, {"error": {"message": f"Unknown endpoint {path}"}})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if not self._require_auth():
            return

        mgr: ModelLifecycleManager = self.server.manager
        body = self._read_json_body()
        if body is None:
            return

        if path == "/spark/switch":
            try:
                snap = mgr.switch_to(body.get("model", ""), wait=bool(body.get("wait", True)))
                self._send_json(200, snap)
            except GatewayError as exc:
                self._send_error_json(exc)
            return

        if path == "/spark/unload":
            try:
                snap = mgr.unload(force=bool(body.get("force", False)))
                self._send_json(200, snap)
            except GatewayError as exc:
                self._send_error_json(exc)
            return

        if path == "/spark/config":
            if "idle_timeout_s" not in body:
                self._send_json(400, {"error": {"message": "Missing idle_timeout_s"}})
                return
            try:
                snap = mgr.set_idle_timeout(float(body["idle_timeout_s"]))
                self._send_json(200, snap)
            except Exception as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
            return

        if path == "/spark/reload":
            try:
                mgr.reload_registry()
                self._send_json(200, mgr.snapshot_status())
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc)}})
            return

        if path == "/v1/chat/completions":
            self._handle_chat_completions(body)
            return

        if path == "/v1/responses":
            self._handle_responses(body)
            return

        self._send_json(404, {"error": {"message": f"Unknown endpoint {path}"}})

    def _handle_chat_completions(self, body: dict):
        mgr: ModelLifecycleManager = self.server.manager
        requested_model = body.get("model", "")
        try:
            lease_id, target = mgr.acquire_lease(requested_model, endpoint="chat")
        except GatewayError as exc:
            self._send_error_json(exc)
            return

        try:
            fwd = dict(body)
            fwd["model"] = target["backend_model_id"]
            stream = bool(fwd.get("stream", False))
            url = mgr.controller.backend_url(target) + "/v1/chat/completions"
            up_req = urllib.request.Request(
                url,
                data=json.dumps(fwd).encode("utf-8"),
                headers=self._backend_headers(),
                method="POST",
            )
            t0 = time.monotonic()
            pmeta = _extract_prompt_meta(fwd, "/v1/chat/completions")
            live_entry = _make_live_entry(target["id"], pmeta)
            mgr.record_request(live_entry)
            try:
                up = urllib.request.urlopen(up_req, timeout=900)
            except urllib.error.HTTPError as e:
                live_entry.update({"live_phase": "done", "finish": "error", "total_s": round(time.monotonic() - t0, 2)})
                raw = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                live_entry.update({"live_phase": "done", "finish": "error", "total_s": round(time.monotonic() - t0, 2)})
                self._send_json(502, {"error": {"message": f"Upstream error: {e}"}})
                return

            with up:
                if not stream:
                    raw = up.read()
                    elapsed = max(0.001, time.monotonic() - t0)
                    try:
                        j = json.loads(raw.decode("utf-8"))
                        u = j.get("usage") or {}
                        ch = (j.get("choices") or [{}])[0]
                        msg = ch.get("message") or {}
                        gen_tok = int(u.get("completion_tokens") or 0)
                        pr_tok = int(u.get("prompt_tokens") or pmeta["est_prompt_tok"])
                        c_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                        hit_pct = round((c_tok / pr_tok * 100.0), 1) if pr_tok > 0 else 0.0
                        tcalls = []
                        for tc in msg.get("tool_calls") or []:
                            fn = tc.get("function") or {}
                            tcalls.append({
                                "id": tc.get("id") or "",
                                "name": fn.get("name") or "",
                                "arguments": fn.get("arguments") or "",
                            })
                        out_txt = str(msg.get("content") or "")
                        rc_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                        live_entry.update({
                            "live_phase": "done",
                            "output_preview": re.sub(r"\s+", " ", out_txt).strip()[:240],
                            "reasoning_text": rc_txt[:32768],
                            "output_text": out_txt[:32768],
                            "reasoning_chars": len(rc_txt),
                            "output_chars": len(out_txt),
                            "tool_calls": _format_tool_calls_list(tcalls),
                            "prompt": pr_tok,
                            "cached": c_tok,
                            "hit_pct": hit_pct,
                            "gen": gen_tok,
                            "ttft_ms": round(elapsed * 1000.0, 1),
                            "total_s": round(elapsed, 2),
                            "prefill_tps": round(max(0, pr_tok - c_tok) / elapsed, 1) if pr_tok > 0 else 0.0,
                            "tps": round(gen_tok / elapsed, 2) if gen_tok else 0.0,
                            "finish": ch.get("finish_reason") or ("tool_calls" if tcalls else "stop"),
                        })
                    except Exception:
                        live_entry["finish"] = "error"
                    self.send_response(up.status)
                    self.send_header("Content-Type", up.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self.send_response(up.status)
                self.send_header("Content-Type", up.headers.get("Content-Type", "text/event-stream; charset=utf-8"))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                t_first = None
                chunks = 0
                usage = None
                fin = "stop"
                rc_chars = 0
                out_chars = 0
                rc_buf: list[str] = []
                out_buf: list[str] = []
                stream_tools: dict[int, dict] = {}
                try:
                    for line in up:
                        if line.startswith(b"data:"):
                            val = line[5:].strip()
                            if val and val != b"[DONE]":
                                if t_first is None:
                                    t_first = time.monotonic() - t0
                                    live_entry["ttft_ms"] = round(t_first * 1000.0, 1)
                                chunks += 1
                                try:
                                    ev = json.loads(val.decode("utf-8"))
                                    if ev.get("usage"):
                                        usage = ev["usage"]
                                    chs = ev.get("choices") or []
                                    if chs:
                                        if chs[0].get("finish_reason"):
                                            fin = chs[0]["finish_reason"]
                                        d = chs[0].get("delta") or {}
                                        rc = d.get("reasoning_content") or d.get("reasoning") or ""
                                        if rc:
                                            rc_chars += len(rc)
                                            if rc_chars <= 32768:
                                                rc_buf.append(rc)
                                            live_entry["live_phase"] = "thinking"
                                        ct = d.get("content") or ""
                                        if ct:
                                            out_chars += len(ct)
                                            if out_chars <= 32768:
                                                out_buf.append(ct)
                                            live_entry["live_phase"] = "writing"
                                        for tc in d.get("tool_calls") or []:
                                            ti = int(tc.get("index", 0))
                                            fn = tc.get("function") or {}
                                            if ti not in stream_tools:
                                                stream_tools[ti] = {
                                                    "id": tc.get("id") or "",
                                                    "name": fn.get("name") or "",
                                                    "args": [],
                                                }
                                            else:
                                                if fn.get("name") and not stream_tools[ti]["name"]:
                                                    stream_tools[ti]["name"] = fn["name"]
                                                if tc.get("id") and not stream_tools[ti]["id"]:
                                                    stream_tools[ti]["id"] = tc["id"]
                                            if fn.get("arguments"):
                                                stream_tools[ti]["args"].append(fn["arguments"])
                                            live_entry["live_phase"] = "tool_call"
                                            live_entry["live_tool"] = stream_tools[ti]["name"] or "tool"
                                except Exception:
                                    pass
                                # Lightweight throttled live-entry update (~every 8 chunks, zero lock)
                                if chunks == 1 or chunks % 8 == 0:
                                    el = max(0.01, time.monotonic() - t0)
                                    gs = max(0.01, el - (t_first or 0.0))
                                    live_entry["gen"] = chunks
                                    live_entry["total_s"] = round(el, 2)
                                    live_entry["tps"] = round(chunks / gs, 2)
                                    live_entry["reasoning_chars"] = rc_chars
                                    live_entry["output_chars"] = out_chars
                                    phase = live_entry.get("live_phase")
                                    if phase == "tool_call" and stream_tools:
                                        last_st = stream_tools[max(stream_tools)]
                                        live_entry["live_snippet"] = _rolling_snippet("".join(last_st["args"][-20:]), 135)
                                        live_entry["tool_calls"] = _format_tool_calls_list([
                                            {"id": st["id"], "name": st["name"], "arguments": "".join(st["args"])}
                                            for _, st in sorted(stream_tools.items())
                                        ])
                                    elif phase == "writing" and out_buf:
                                        live_entry["live_snippet"] = _rolling_snippet("".join(out_buf[-25:]), 135)
                                    elif phase == "thinking" and rc_buf:
                                        live_entry["live_snippet"] = _rolling_snippet("".join(rc_buf[-25:]), 135)
                        self.wfile.write(line)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    fin = "cancelled"
                finally:
                    total_s = max(0.001, time.monotonic() - t0)
                    ttft_s = t_first or total_s
                    gen_s = max(0.001, total_s - (t_first or 0.0))
                    u = usage or {}
                    gen_tok = int(u.get("completion_tokens") or chunks)
                    pr_tok = int(u.get("prompt_tokens") or pmeta["est_prompt_tok"])
                    c_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                    hit_pct = round((c_tok / pr_tok * 100.0), 1) if pr_tok > 0 else 0.0
                    prefill_tps = round(max(0, pr_tok - c_tok) / max(0.01, ttft_s), 1) if pr_tok > 0 else 0.0
                    tcalls = [
                        {"id": st["id"], "name": st["name"], "arguments": "".join(st["args"])}
                        for _, st in sorted(stream_tools.items())
                    ]
                    if tcalls and fin == "stop":
                        fin = "tool_calls"
                    full_out = "".join(out_buf)
                    full_rc = "".join(rc_buf)
                    live_entry.update({
                        "live_phase": "done",
                        "output_preview": re.sub(r"\s+", " ", full_out).strip()[:240],
                        "reasoning_text": full_rc[:32768],
                        "output_text": full_out[:32768],
                        "reasoning_chars": rc_chars,
                        "output_chars": out_chars,
                        "tool_calls": _format_tool_calls_list(tcalls),
                        "prompt": pr_tok,
                        "cached": c_tok,
                        "hit_pct": hit_pct,
                        "gen": gen_tok,
                        "ttft_ms": round(ttft_s * 1000.0, 1),
                        "total_s": round(total_s, 2),
                        "prefill_tps": prefill_tps,
                        "tps": round(gen_tok / gen_s, 2) if gen_tok else 0.0,
                        "finish": fin,
                    })
        finally:
            mgr.release_lease(lease_id)

    def _handle_responses(self, body: dict):
        mgr: ModelLifecycleManager = self.server.manager
        requested_model = body.get("model") or mgr.active_model_id or "DeepSeek-V4.1-Flash"
        try:
            lease_id, target = mgr.acquire_lease(requested_model, endpoint="responses")
        except GatewayError as exc:
            self._send_error_json(exc)
            return

        try:
            chat_req = translate_responses_request(body, target["backend_model_id"])
            pmeta = _extract_prompt_meta(chat_req, "/v1/responses")
            live_resp = _make_live_entry(target["id"], pmeta)
            mgr.record_request(live_resp)
            t0 = time.monotonic()
            stream = bool(chat_req.get("stream"))
            model_name = target["id"]
            resp_id = f"resp_{uuid.uuid4().hex[:24]}"
            created = int(time.time())

            url = mgr.controller.backend_url(target) + "/v1/chat/completions"
            up_req = urllib.request.Request(
                url,
                data=json.dumps(chat_req).encode("utf-8"),
                headers=self._backend_headers(),
                method="POST",
            )
            try:
                up = urllib.request.urlopen(up_req, timeout=900)
            except urllib.error.HTTPError as e:
                raw = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                self._send_json(502, {"error": {"message": f"Upstream error: {e}"}})
                return

            if not stream:
                with up:
                    data = json.loads(up.read().decode("utf-8"))
                choice = (data.get("choices") or [{}])[0]
                finish_reason = choice.get("finish_reason")
                msg = choice.get("message") or {}
                output = []
                if msg.get("content"):
                    output.append({
                        "id": f"msg_{uuid.uuid4().hex[:16]}",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": msg["content"], "annotations": []}],
                    })
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    output.append({
                        "id": f"fc_{uuid.uuid4().hex[:16]}",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", "{}"),
                    })
                is_incomplete = finish_reason == "length"
                elapsed = max(0.001, time.monotonic() - t0)
                u = data.get("usage") or {}
                pr_tok = int(u.get("prompt_tokens") or pmeta["est_prompt_tok"])
                c_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                gen_tok = int(u.get("completion_tokens") or 0)
                tcalls = [
                    {"id": (tc.get("id") or ""), "name": ((tc.get("function") or {}).get("name") or ""), "arguments": ((tc.get("function") or {}).get("arguments") or "")}
                    for tc in (msg.get("tool_calls") or [])
                ]
                out_txt = str(msg.get("content") or "")
                rc_txt = str(msg.get("reasoning_content") or "")
                live_resp.update({
                    "output_preview": re.sub(r"\s+", " ", out_txt).strip()[:240],
                    "reasoning_text": rc_txt[:32768],
                    "output_text": out_txt[:32768],
                    "reasoning_chars": len(rc_txt),
                    "output_chars": len(out_txt),
                    "tool_calls": _format_tool_calls_list(tcalls),
                    "prompt": pr_tok,
                    "cached": c_tok,
                    "hit_pct": round((c_tok / pr_tok * 100.0), 1) if pr_tok > 0 else 0.0,
                    "gen": gen_tok,
                    "ttft_ms": round(elapsed * 1000.0, 1),
                    "total_s": round(elapsed, 2),
                    "prefill_tps": round(max(0, pr_tok - c_tok) / elapsed, 1) if pr_tok > 0 else 0.0,
                    "tps": round(gen_tok / elapsed, 2) if gen_tok else 0.0,
                    "finish": finish_reason or ("tool_calls" if tcalls else "stop"),
                })
                resp_obj = build_response_obj(
                    resp_id,
                    model_name,
                    created,
                    "incomplete" if is_incomplete else "completed",
                    output,
                    data.get("usage"),
                    incomplete_reason="max_output_tokens" if is_incomplete else None,
                )
                self._send_json(200, resp_obj)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            seq = 0

            def send_ev(event_type: str, payload: dict):
                nonlocal seq
                payload["type"] = event_type
                payload["sequence_number"] = seq
                seq += 1
                chunk = f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            send_ev("response.created", {"response": build_response_obj(resp_id, model_name, created, "in_progress", [])})
            send_ev("response.in_progress", {"response": build_response_obj(resp_id, model_name, created, "in_progress", [])})

            output_items = []
            next_out_idx = 0
            reasoning_started = False
            reasoning_idx = None
            reasoning_id = f"rs_{uuid.uuid4().hex[:16]}"
            reasoning_buf = []
            msg_started = False
            msg_idx = None
            msg_id = f"msg_{uuid.uuid4().hex[:16]}"
            msg_buf = []
            tool_state: dict[int, dict] = {}
            usage = None
            finish_reason = None

            def close_reasoning():
                nonlocal reasoning_started
                if not reasoning_started:
                    return
                full_r = "".join(reasoning_buf)
                send_ev("response.reasoning_summary_text.done", {
                    "item_id": reasoning_id,
                    "output_index": reasoning_idx,
                    "summary_index": 0,
                    "text": full_r,
                })
                item = {"id": reasoning_id, "type": "reasoning", "summary": [{"type": "summary_text", "text": full_r}]}
                send_ev("response.output_item.done", {"output_index": reasoning_idx, "item": item})
                output_items.append(item)
                reasoning_started = False

            def close_msg():
                nonlocal msg_started
                if not msg_started:
                    return
                full_t = "".join(msg_buf)
                send_ev("response.output_text.done", {
                    "item_id": msg_id,
                    "output_index": msg_idx,
                    "content_index": 0,
                    "text": full_t,
                })
                send_ev("response.content_part.done", {
                    "item_id": msg_id,
                    "output_index": msg_idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": full_t, "annotations": []},
                })
                item = {
                    "id": msg_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": full_t, "annotations": []}],
                }
                send_ev("response.output_item.done", {"output_index": msg_idx, "item": item})
                output_items.append(item)
                msg_started = False

            try:
                with up:
                    for raw_line in up:
                        if not raw_line.startswith(b"data:"):
                            continue
                        data_str = raw_line[5:].strip()
                        if not data_str or data_str == b"[DONE]":
                            break
                        try:
                            ev = json.loads(data_str.decode("utf-8"))
                        except Exception:
                            continue
                        if ev.get("usage"):
                            usage = ev["usage"]
                        choices = ev.get("choices") or []
                        if not choices:
                            continue
                        if choices[0].get("finish_reason"):
                            finish_reason = choices[0]["finish_reason"]
                        delta = choices[0].get("delta") or {}

                        rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if rc:
                            live_resp["live_phase"] = "thinking"
                            if len(reasoning_buf) % 8 == 0:
                                live_resp["live_snippet"] = _rolling_snippet("".join(reasoning_buf[-20:]) + rc, 135)
                            if not reasoning_started:
                                reasoning_idx = next_out_idx
                                next_out_idx += 1
                                reasoning_started = True
                                send_ev("response.output_item.added", {
                                    "output_index": reasoning_idx,
                                    "item": {"id": reasoning_id, "type": "reasoning", "summary": []},
                                })
                                send_ev("response.reasoning_summary_part.added", {
                                    "item_id": reasoning_id,
                                    "output_index": reasoning_idx,
                                    "summary_index": 0,
                                    "part": {"type": "summary_text", "text": ""},
                                })
                            reasoning_buf.append(rc)
                            send_ev("response.reasoning_summary_text.delta", {
                                "item_id": reasoning_id,
                                "output_index": reasoning_idx,
                                "summary_index": 0,
                                "delta": rc,
                            })

                        txt = delta.get("content") or ""
                        if txt:
                            live_resp["live_phase"] = "writing"
                            if len(msg_buf) % 8 == 0:
                                live_resp["live_snippet"] = _rolling_snippet("".join(msg_buf[-20:]) + txt, 135)
                            close_reasoning()
                            if not msg_started:
                                msg_idx = next_out_idx
                                next_out_idx += 1
                                msg_started = True
                                send_ev("response.output_item.added", {
                                    "output_index": msg_idx,
                                    "item": {
                                        "id": msg_id,
                                        "type": "message",
                                        "status": "in_progress",
                                        "role": "assistant",
                                        "content": [],
                                    },
                                })
                                send_ev("response.content_part.added", {
                                    "item_id": msg_id,
                                    "output_index": msg_idx,
                                    "content_index": 0,
                                    "part": {"type": "output_text", "text": "", "annotations": []},
                                })
                            msg_buf.append(txt)
                            send_ev("response.output_text.delta", {
                                "item_id": msg_id,
                                "output_index": msg_idx,
                                "content_index": 0,
                                "delta": txt,
                            })

                        for tc in delta.get("tool_calls") or []:
                            close_reasoning()
                            close_msg()
                            t_idx = int(tc.get("index", 0))
                            fn = tc.get("function") or {}
                            live_resp["live_phase"] = "tool_call"
                            if fn.get("name"):
                                live_resp["live_tool"] = fn["name"]
                            if fn.get("arguments"):
                                live_resp["live_snippet"] = _rolling_snippet(fn["arguments"], 135)
                            if t_idx not in tool_state:
                                out_idx = next_out_idx
                                next_out_idx += 1
                                item_id = f"fc_{uuid.uuid4().hex[:16]}"
                                call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                                name = fn.get("name") or ""
                                tool_state[t_idx] = {
                                    "out_idx": out_idx,
                                    "item_id": item_id,
                                    "call_id": call_id,
                                    "name": name,
                                    "args": [],
                                }
                                send_ev("response.output_item.added", {
                                    "output_index": out_idx,
                                    "item": {
                                        "id": item_id,
                                        "type": "function_call",
                                        "status": "in_progress",
                                        "call_id": call_id,
                                        "name": name,
                                        "arguments": "",
                                    },
                                })
                            else:
                                if fn.get("name") and not tool_state[t_idx]["name"]:
                                    tool_state[t_idx]["name"] = fn["name"]
                            arg_delta = fn.get("arguments") or ""
                            if arg_delta:
                                tool_state[t_idx]["args"].append(arg_delta)
                                send_ev("response.function_call_arguments.delta", {
                                    "item_id": tool_state[t_idx]["item_id"],
                                    "output_index": tool_state[t_idx]["out_idx"],
                                    "delta": arg_delta,
                                })

                close_reasoning()
                close_msg()
                for t_idx in sorted(tool_state):
                    st = tool_state[t_idx]
                    full_args = "".join(st["args"]) or "{}"
                    send_ev("response.function_call_arguments.done", {
                        "item_id": st["item_id"],
                        "output_index": st["out_idx"],
                        "arguments": full_args,
                    })
                    item = {
                        "id": st["item_id"],
                        "type": "function_call",
                        "status": "completed",
                        "call_id": st["call_id"],
                        "name": st["name"],
                        "arguments": full_args,
                    }
                    send_ev("response.output_item.done", {"output_index": st["out_idx"], "item": item})
                    output_items.append(item)

                is_incomplete = finish_reason == "length"
                total_s = max(0.001, time.monotonic() - t0)
                u = usage or {}
                pr_tok = int(u.get("prompt_tokens") or pmeta["est_prompt_tok"])
                c_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                gen_tok = int(u.get("completion_tokens") or (len(reasoning_buf) + len(msg_buf)))
                tcalls = [
                    {"id": st["call_id"], "name": st["name"], "arguments": "".join(st["args"]) or "{}"}
                    for _, st in sorted(tool_state.items())
                ]
                full_out = "".join(msg_buf)
                full_rc = "".join(reasoning_buf)
                live_resp.update({
                    "output_preview": re.sub(r"\s+", " ", full_out).strip()[:240],
                    "reasoning_text": full_rc[:32768],
                    "output_text": full_out[:32768],
                    "reasoning_chars": len(full_rc),
                    "output_chars": len(full_out),
                    "tool_calls": _format_tool_calls_list(tcalls),
                    "prompt": pr_tok,
                    "cached": c_tok,
                    "hit_pct": round((c_tok / pr_tok * 100.0), 1) if pr_tok > 0 else 0.0,
                    "gen": gen_tok,
                    "ttft_ms": round(total_s * 1000.0, 1),
                    "total_s": round(total_s, 2),
                    "tps": round(gen_tok / total_s, 2) if gen_tok else 0.0,
                    "finish": finish_reason or ("tool_calls" if tcalls else "stop"),
                })
                final_ev = "response.incomplete" if is_incomplete else "response.completed"
                send_ev(final_ev, {
                    "response": build_response_obj(
                        resp_id,
                        model_name,
                        created,
                        "incomplete" if is_incomplete else "completed",
                        output_items,
                        usage,
                        incomplete_reason="max_output_tokens" if is_incomplete else None,
                    ),
                })
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            mgr.release_lease(lease_id)


def main():
    host = os.environ.get("GATEWAY_HOST", "127.0.0.1")
    port = int(os.environ.get("GATEWAY_PORT", "4000"))
    registry = os.environ.get("SPARK_MODELS_FILE", DEFAULT_REGISTRY)
    key_path = os.environ.get("SPARK_KEY_PATH", DEFAULT_KEY_PATH)
    state_file = os.environ.get("GATEWAY_STATE_FILE", DEFAULT_STATE_FILE)
    idle_env = os.environ.get("GATEWAY_IDLE_TIMEOUT_S")
    idle_override = float(idle_env) if idle_env is not None and idle_env != "" else None

    controller = SystemBackendController(GUIDE_DIR, key_path)
    manager = ModelLifecycleManager(
        registry_path=registry,
        controller=controller,
        state_file=state_file,
        idle_timeout_override=idle_override,
    )
    srv = GatewayServer((host, port), GatewayHandler, manager, key_path)
    print(
        f"spark-gateway listening on http://{host}:{port} "
        f"(active={manager.active_model_id}, state={manager.state}, idle_timeout_s={manager.idle_timeout_s})",
        flush=True,
    )
    try:
        srv.serve_forever()
    finally:
        manager.shutdown()


if __name__ == "__main__":
    main()
