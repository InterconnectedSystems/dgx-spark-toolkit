#!/usr/bin/env python3
"""DGX Spark Cluster Environment & Model-Runtime Stack Prober.

Pure Python 3 stdlib module shared by:
  - telemetry/node-mem-agent.py (peer node facts on private DAC /mem)
  - gateway/spark-gateway.py    (Node 1 GET /spark/env + /spark/cluster-mem summary)
  - telemetry/spark-telemetry.py (TUI + PyQt5 GUI + offline fallback)

Design guarantees:
  - Fast & cached: node facts cached 60s, runtime stacks cached 120s.
  - Zero inference interference: Docker image Python package probing only runs
    when explicitly permitted on idle (active_leases == 0, not switching), in a
    single-slot background thread with --network=none --read-only --cpus=1
    --memory=512m --pids-limit=64 (NO --gpus), and caches permanently per image
    SHA256 on disk.
  - Model-relevant scope only: host GPU/CUDA/OS/fabric + per-model-runtime libs.
"""
from __future__ import annotations

from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shlex
import socket
import subprocess
import threading
import time
from typing import Callable

CACHE_DIR = Path.home() / ".cache" / "spark-telemetry"
IMAGE_PKG_CACHE_PATH = CACHE_DIR / "image-pkg-cache.json"

NODE_ENV_TTL_S = 60.0
RUNTIME_STACK_TTL_S = 120.0

TRACKED_IMAGE_PREFIXES = (
    "ds41-fast:",
    "tensorfold-dsv41:",
    "m5f-plus:",
    "eugr/spark-vllm-b12x:",
    "vllm/",
    "sglang/",
)

HOST_ML_PACKAGES = (
    "torch",
    "tensorflow",
    "triton",
    "vllm",
    "transformers",
)

# Model-relevant Python distributions to inspect inside Python-based model images.
IMAGE_PY_PACKAGES = (
    ("vllm", "vLLM"),
    ("torch", "PyTorch"),
    ("triton", "Triton"),
    ("flashinfer-python", "FlashInfer"),
    ("flashinfer", "FlashInfer"),
    ("b12x", "b12x"),
    ("transformers", "Transformers"),
    ("safetensors", "Safetensors"),
    ("nvidia-cutlass-dsl", "CUTLASS DSL"),
    ("cutlass", "CUTLASS"),
    ("tensorrt", "TensorRT"),
    ("flash-attn", "FlashAttn"),
    ("tensorflow", "TensorFlow"),
)

_PY_DIST_PROBE_CODE = (
    "import importlib.metadata as m, json\n"
    "names = ["
    "'vllm','torch','triton','flashinfer-python','flashinfer','b12x',"
    "'transformers','safetensors','nvidia-cutlass-dsl','cutlass',"
    "'tensorrt','flash-attn','tensorflow'"
    "]\n"
    "out = {}\n"
    "for n in names:\n"
    "    try:\n"
    "        out[n] = m.version(n)\n"
    "    except Exception:\n"
    "        pass\n"
    "print(json.dumps(out))\n"
)

_NODE_CACHE_LOCK = threading.Lock()
_NODE_CACHE: tuple[float, dict] = (0.0, {})

_RUNTIME_CACHE_LOCK = threading.Lock()
_RUNTIME_CACHE: tuple[float, str, list[dict]] = (0.0, "", [])

_PROBE_LOCK = threading.Lock()
_PROBING_IDS: set[str] = set()
_IMAGE_PKG_MEM_CACHE: dict[str, dict] | None = None

_CPU_TEMP_PATHS: tuple[Path, ...] | None = None
_CPU_TEMP_LOCK = threading.Lock()
_GB10_CPU_ZONES = ("TS0P", "TS0E", "TS1P", "TS1E")


def _discover_cpu_temp_paths() -> tuple[Path, ...]:
    """Discover CPU die thermal sensor sysfs paths ONCE per process (zero per-poll scanning)."""
    global _CPU_TEMP_PATHS
    if _CPU_TEMP_PATHS is not None:
        return _CPU_TEMP_PATHS
    with _CPU_TEMP_LOCK:
        if _CPU_TEMP_PATHS is not None:
            return _CPU_TEMP_PATHS
        therm_root = Path("/sys/class/thermal")
        gb10_paths: list[Path] = []
        tsoc_paths: list[Path] = []
        named_paths: list[Path] = []
        if therm_root.is_dir():
            try:
                zones = sorted(therm_root.glob("thermal_zone*"))
            except OSError:
                zones = []
            for z in zones:
                tfile = z / "temp"
                if not tfile.is_file():
                    continue
                acpi_path = ""
                for pf in (z / "device" / "path", z / "device" / "firmware_node" / "path"):
                    try:
                        if pf.is_file():
                            acpi_path = pf.read_text(encoding="utf-8", errors="replace").strip()
                            if acpi_path:
                                break
                    except OSError:
                        pass
                tail = acpi_path.rsplit(".", 1)[-1].upper() if acpi_path else ""
                if tail in _GB10_CPU_ZONES:
                    gb10_paths.append(tfile)
                    continue
                if tail == "TSOC":
                    tsoc_paths.append(tfile)
                try:
                    ztype = (z / "type").read_text(encoding="utf-8", errors="replace").strip().lower()
                except OSError:
                    ztype = ""
                if ztype in ("x86_pkg_temp", "cpu-thermal", "cpu_thermal", "soc-thermal", "soc_thermal", "tcpu"):
                    named_paths.append(tfile)

        if gb10_paths:
            _CPU_TEMP_PATHS = tuple(gb10_paths)
            return _CPU_TEMP_PATHS
        if named_paths:
            _CPU_TEMP_PATHS = tuple(named_paths)
            return _CPU_TEMP_PATHS
        if tsoc_paths:
            _CPU_TEMP_PATHS = tuple(tsoc_paths)
            return _CPU_TEMP_PATHS

        hwmon_root = Path("/sys/class/hwmon")
        hw_pref: list[Path] = []
        hw_any: list[Path] = []
        if hwmon_root.is_dir():
            try:
                hws = sorted(hwmon_root.glob("hwmon*"))
            except OSError:
                hws = []
            for h in hws:
                try:
                    hname = (h / "name").read_text(encoding="utf-8", errors="replace").strip().lower()
                except OSError:
                    continue
                if hname not in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz"):
                    continue
                for inp in sorted(h.glob("temp*_input")):
                    lbl_f = Path(str(inp).replace("_input", "_label"))
                    lbl = ""
                    try:
                        if lbl_f.is_file():
                            lbl = lbl_f.read_text(encoding="utf-8", errors="replace").strip().lower()
                    except OSError:
                        pass
                    if any(tok in lbl for tok in ("package", "tctl", "tdie", "cpu")):
                        hw_pref.append(inp)
                    else:
                        hw_any.append(inp)
        _CPU_TEMP_PATHS = tuple(hw_pref or hw_any)
        return _CPU_TEMP_PATHS


def read_cpu_temp_c(paths: tuple[Path, ...] | None = None) -> float | None:
    """Read peak CPU die temperature in Celsius via direct sysfs reads (~40 us, 0 subprocesses)."""
    sensor_paths = _discover_cpu_temp_paths() if paths is None else paths
    if not sensor_paths:
        return None
    best: float | None = None
    for p in sensor_paths:
        try:
            raw = p.read_text(encoding="utf-8").strip()
            val = float(raw)
            c = (val / 1000.0) if val > 200.0 else val
            if 0.0 < c < 140.0 and (best is None or c > best):
                best = c
        except Exception:
            continue
    return round(best, 1) if best is not None else None


class CpuUsageTracker:
    """Zero-allocation /proc/stat line-1 CPU utilization tracker (2 integers in memory)."""

    __slots__ = ("_prev_total", "_prev_idle", "_last_pct", "_lock")

    def __init__(self) -> None:
        self._prev_total: int = 0
        self._prev_idle: int = 0
        self._last_pct: float | None = None
        self._lock = threading.Lock()

    @staticmethod
    def parse_proc_stat_line(line: str) -> tuple[int, int] | None:
        parts = line.split()
        if len(parts) < 5 or not parts[0].startswith("cpu"):
            return None
        try:
            nums = [int(x) for x in parts[1:]]
        except ValueError:
            return None
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total = sum(nums)
        return total, idle

    def sample_pct(self, stat_line: str | None = None) -> float | None:
        if stat_line is None:
            try:
                with open("/proc/stat", "r", encoding="utf-8") as fh:
                    stat_line = fh.readline()
            except OSError:
                return None
        parsed = self.parse_proc_stat_line(stat_line)
        if parsed is None:
            return None
        total, idle = parsed
        with self._lock:
            pt, pi, last_p = self._prev_total, self._prev_idle, self._last_pct
            if pt <= 0:
                self._prev_total, self._prev_idle = total, idle
                return None
            dt = total - pt
            di = idle - pi
            if dt <= 0:
                return last_p if last_p is not None else 0.0
            self._prev_total, self._prev_idle = total, idle
            pct = round(max(0.0, min(100.0, (1.0 - (max(0, di) / dt)) * 100.0)), 1)
            self._last_pct = pct
            return pct


def read_local_cpu(tracker: CpuUsageTracker | None = None) -> dict:
    """Read local CPU utilization (%) and peak die temperature (C) with zero subprocesses."""
    util = tracker.sample_pct() if tracker is not None else None
    temp = read_cpu_temp_c()
    if util is None and temp is None:
        return {"available": False}
    return {
        "available": True,
        "util_pct": float(util) if util is not None else 0.0,
        "temp_c": float(temp) if temp is not None else 0.0,
        "cores": os.cpu_count() or 0,
    }


def _can_sg_docker() -> bool:
    """Return True only if current user belongs to 'docker' group (avoids password hang)."""
    try:
        import grp
        import pwd
        user = pwd.getpwuid(os.getuid()).pw_name
        g = grp.getgrnam("docker")
        return (g.gr_gid in os.getgroups()) or (user in g.gr_mem)
    except Exception:
        return False


def _run_cmd(cmd: list[str], timeout: float = 2.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout or "").strip()
    except Exception:
        return -1, ""


def _run_docker(args: list[str], timeout: float = 2.5) -> tuple[int, str]:
    rc, out = _run_cmd(["docker", *args], timeout=timeout)
    if rc == 0:
        return rc, out
    if not _can_sg_docker():
        return rc, out
    quoted = " ".join(shlex.quote(a) for a in ["docker", *args])
    return _run_cmd(["sg", "docker", "-c", quoted], timeout=timeout)


def _clean_ver(v: str) -> str:
    s = str(v or "").strip()
    if not s:
        return ""
    s = re.sub(r"-0ubuntu[^\s]*$", "", s)
    s = re.sub(r"-2ubuntu[^\s]*$", "", s)
    s = re.sub(r"-1(\+cuda[\d.]+)?$", "", s)
    return s.strip()


def _parse_kv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def parse_nvidia_smi_header(text: str) -> tuple[str, str]:
    """Extract (driver_version, driver_cuda_version) from `nvidia-smi` table output."""
    drv = ""
    cuda = ""
    m_drv = re.search(r"Driver Version:\s*([0-9][0-9A-Za-z._-]*)", text)
    if m_drv:
        drv = m_drv.group(1)
    m_cuda = re.search(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)*)", text)
    if m_cuda:
        cuda = m_cuda.group(1)
    return drv, cuda


def parse_cuda_version_json(data: dict) -> dict[str, str]:
    """Extract host_cuda, nvcc, and cudart versions from /usr/local/cuda/version.json."""
    if not isinstance(data, dict):
        return {}

    def _v(key: str) -> str:
        entry = data.get(key)
        if isinstance(entry, dict):
            return str(entry.get("version") or "").strip()
        return ""

    return {
        "host_cuda": _v("cuda"),
        "nvcc": _v("cuda_nvcc") or _v("cuda_crt"),
        "cudart": _v("cuda_cudart"),
        "cublas": _v("libcublas"),
    }


def _read_dpkg_version(pkg: str) -> str:
    rc, out = _run_cmd(["dpkg-query", "-W", "-f=${Version}", pkg], timeout=1.5)
    if rc == 0 and out and "no packages found" not in out.lower():
        return _clean_ver(out.splitlines()[0])
    return ""


def _read_host_nccl() -> str:
    rt_dir = Path.home() / ".local" / "share" / "spark-runtime"
    if rt_dir.is_dir():
        vers = []
        for entry in rt_dir.iterdir():
            m = re.match(r"^nccl-([0-9][0-9A-Za-z._-]*)$", entry.name)
            if m and entry.is_dir():
                vers.append(m.group(1))
        if vers:
            vers.sort()
            return vers[-1]
    return _read_dpkg_version("libnccl2")


def _read_warpgrid_version() -> str:
    wg_bin = Path(os.path.expanduser(os.environ.get("WARPGRID_BIN", "~/.local/share/spark-guide-warpgrid/warpgrid")))
    if wg_bin.is_file() and os.access(wg_bin, os.X_OK):
        rc, out = _run_cmd([str(wg_bin), "--version"], timeout=1.5)
        if rc == 0 and out:
            first = out.splitlines()[0].strip()
            m = re.search(r"(v?[0-9]+\.[0-9]+(?:\.[0-9A-Za-z._-]+)?)", first)
            return m.group(1) if m else first
    return ""


def _read_docker_images_map() -> dict[str, str]:
    rc, out = _run_docker(["images", "--format", "{{.Repository}}:{{.Tag}}\t{{.ID}}"], timeout=2.5)
    if rc != 0 or not out:
        return {}
    images: dict[str, str] = {}
    for ln in out.splitlines():
        if "\t" not in ln:
            continue
        ref, img_id = ln.split("\t", 1)
        ref = ref.strip()
        img_id = img_id.strip()
        if not ref or "<none>" in ref or ref.endswith("-packer"):
            continue
        if any(ref.startswith(pref) for pref in TRACKED_IMAGE_PREFIXES):
            images[ref] = img_id
    return images


def _read_host_ml_packages() -> dict[str, str]:
    found: dict[str, str] = {}
    for pkg in HOST_ML_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
            if ver:
                found[pkg] = ver
        except Exception:
            pass
    return found


def collect_node_env(force: bool = False) -> dict:
    """Collect host-level model/CUDA/driver/OS/fabric versions (cached 60s)."""
    global _NODE_CACHE
    now = time.monotonic()
    with _NODE_CACHE_LOCK:
        ts, cached = _NODE_CACHE
        if not force and cached and (now - ts) < NODE_ENV_TTL_S:
            return dict(cached)

    host = socket.gethostname().split(".")[0]
    gpu_name = ""
    driver = ""
    driver_cuda = ""

    rc, smi_q = _run_cmd(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        timeout=2.0,
    )
    if rc == 0 and smi_q:
        parts = [p.strip() for p in smi_q.splitlines()[0].split(",")]
        if len(parts) >= 1:
            gpu_name = parts[0]
        if len(parts) >= 2:
            driver = parts[1]

    rc_h, smi_full = _run_cmd(["nvidia-smi"], timeout=2.0)
    if rc_h == 0 and smi_full:
        hdr_drv, hdr_cuda = parse_nvidia_smi_header(smi_full)
        if not driver and hdr_drv:
            driver = hdr_drv
        driver_cuda = hdr_cuda

    cuda_info: dict[str, str] = {}
    ver_json = Path("/usr/local/cuda/version.json")
    if ver_json.is_file():
        try:
            cuda_info = parse_cuda_version_json(json.loads(ver_json.read_text(encoding="utf-8")))
        except Exception:
            cuda_info = {}

    nvcc_ver = cuda_info.get("nvcc", "")
    host_cuda = cuda_info.get("host_cuda", "")
    if not nvcc_ver or not host_cuda:
        for nvcc_bin in ("/usr/local/cuda/bin/nvcc", "nvcc"):
            rc_n, nv_out = _run_cmd([nvcc_bin, "--version"], timeout=1.5)
            if rc_n == 0 and nv_out:
                m_rel = re.search(r"release\s+([0-9]+\.[0-9]+)", nv_out)
                m_v = re.search(r"V([0-9]+\.[0-9]+\.[0-9]+)", nv_out)
                if m_v and not nvcc_ver:
                    nvcc_ver = m_v.group(1)
                if m_rel and not host_cuda:
                    host_cuda = m_rel.group(1)
                break

    dgx = _parse_kv_file(Path("/etc/dgx-release"))
    dgx_os = dgx.get("DGX_OTA_VERSION") or dgx.get("DGX_SWBUILD_VERSION") or ""
    os_rel = _parse_kv_file(Path("/etc/os-release"))
    os_name = os_rel.get("PRETTY_NAME") or os_rel.get("NAME") or platform.platform()

    docker_ver = ""
    rc_d, d_out = _run_cmd(["docker", "--version"], timeout=1.5)
    if rc_d == 0 and d_out:
        m_d = re.search(r"Docker version\s+([0-9]+\.[0-9]+\.[0-9A-Za-z._-]*)", d_out)
        docker_ver = m_d.group(1).rstrip(",") if m_d else d_out

    env = {
        "host": host,
        "gpu_name": gpu_name,
        "driver": driver,
        "driver_cuda": driver_cuda,
        "host_cuda": host_cuda,
        "nvcc": nvcc_ver,
        "cudart": cuda_info.get("cudart", ""),
        "dgx_os": dgx_os,
        "os": os_name,
        "kernel": platform.release(),
        "docker": docker_ver,
        "container_toolkit": _read_dpkg_version("nvidia-container-toolkit"),
        "rdma_core": _read_dpkg_version("rdma-core"),
        "python": platform.python_version(),
        "warpgrid": _read_warpgrid_version(),
        "nccl_host": _read_host_nccl(),
        "host_ml_packages": _read_host_ml_packages(),
        "docker_images": _read_docker_images_map(),
    }

    with _NODE_CACHE_LOCK:
        _NODE_CACHE = (now, dict(env))
    return env


def _load_image_pkg_cache() -> dict[str, dict]:
    global _IMAGE_PKG_MEM_CACHE
    with _PROBE_LOCK:
        if _IMAGE_PKG_MEM_CACHE is not None:
            return dict(_IMAGE_PKG_MEM_CACHE)
        data: dict[str, dict] = {}
        try:
            if IMAGE_PKG_CACHE_PATH.is_file():
                raw = json.loads(IMAGE_PKG_CACHE_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    data = raw
        except Exception:
            data = {}
        _IMAGE_PKG_MEM_CACHE = data
        return dict(data)


def _save_image_pkg_cache_entry(image_id: str, entry: dict) -> None:
    global _IMAGE_PKG_MEM_CACHE
    with _PROBE_LOCK:
        if _IMAGE_PKG_MEM_CACHE is None:
            _IMAGE_PKG_MEM_CACHE = {}
        _IMAGE_PKG_MEM_CACHE[image_id] = entry
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = IMAGE_PKG_CACHE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(_IMAGE_PKG_MEM_CACHE, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, IMAGE_PKG_CACHE_PATH)
        except Exception:
            pass


def _schedule_idle_image_pkg_probe(
    image_ref: str,
    image_id: str,
    is_idle_fn: Callable[[], bool] | None = None,
) -> bool:
    """Schedule a single-slot CPU-only, network-disabled Python dist probe if idle."""
    if not image_ref or not image_id:
        return False
    if is_idle_fn is not None:
        try:
            if not is_idle_fn():
                return False
        except Exception:
            return False

    with _PROBE_LOCK:
        if image_id in _PROBING_IDS:
            return True
        if len(_PROBING_IDS) >= 1:
            return True
        _PROBING_IDS.add(image_id)

    def _worker() -> None:
        try:
            if is_idle_fn is not None:
                try:
                    if not is_idle_fn():
                        return
                except Exception:
                    return
            rc, out = _run_docker(
                [
                    "run",
                    "--rm",
                    "--network=none",
                    "--read-only",
                    "--cpus=1",
                    "--memory=512m",
                    "--pids-limit=64",
                    "--entrypoint",
                    "python3",
                    image_ref,
                    "-c",
                    _PY_DIST_PROBE_CODE,
                ],
                timeout=10.0,
            )
            pkgs: dict[str, str] = {}
            status = "error"
            if rc == 0 and out:
                for ln in reversed(out.splitlines()):
                    ln = ln.strip()
                    if ln.startswith("{") and ln.endswith("}"):
                        try:
                            parsed = json.loads(ln)
                            if isinstance(parsed, dict):
                                pkgs = {str(k): str(v) for k, v in parsed.items() if v}
                                status = "ok"
                                break
                        except Exception:
                            pass
            elif "executable file not found" in out.lower() or "no such file" in out.lower():
                status = "no_python"
            _save_image_pkg_cache_entry(
                image_id,
                {
                    "image_ref": image_ref,
                    "status": status,
                    "packages": pkgs,
                    "probed_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                },
            )
            with _RUNTIME_CACHE_LOCK:
                global _RUNTIME_CACHE
                _RUNTIME_CACHE = (0.0, "", [])
        finally:
            with _PROBE_LOCK:
                _PROBING_IDS.discard(image_id)

    t = threading.Thread(target=_worker, name=f"spark-env-probe-{image_id[:8]}", daemon=True)
    t.start()
    return True


def _inspect_docker_image(image_ref: str) -> dict:
    """Read-only `docker image inspect` returning id, created, env dict, labels dict."""
    if not image_ref:
        return {}
    rc, out = _run_docker(["image", "inspect", image_ref], timeout=2.5)
    if rc != 0 or not out:
        return {}
    try:
        arr = json.loads(out)
        if not isinstance(arr, list) or not arr:
            return {}
        obj = arr[0]
        raw_id = str(obj.get("Id") or "")
        short_id = raw_id.replace("sha256:", "")[:12]
        cfg = obj.get("Config") or {}
        env_map: dict[str, str] = {}
        for item in (cfg.get("Env") or []):
            if "=" in item:
                k, v = item.split("=", 1)
                env_map[k] = v
        labels = cfg.get("Labels") or {}
        if not isinstance(labels, dict):
            labels = {}
        return {
            "id": short_id,
            "full_id": raw_id,
            "created": str(obj.get("Created") or ""),
            "env": env_map,
            "labels": {str(k): str(v) for k, v in labels.items()},
        }
    except Exception:
        return {}


def parse_docker_image_metadata(meta: dict) -> dict[str, str]:
    """Extract normalized model-relevant library versions from Docker image Env & Labels."""
    env = meta.get("env") or {}
    labels = meta.get("labels") or {}
    out: dict[str, str] = {}

    def _pick(*keys: str, from_labels: tuple[str, ...] = ()) -> str:
        for k in keys:
            v = str(env.get(k) or "").strip()
            if v:
                return _clean_ver(v)
        for lk in from_labels:
            v = str(labels.get(lk) or "").strip()
            if v:
                return _clean_ver(v)
        return ""

    cuda_v = _pick("CUDA_VERSION")
    if not cuda_v and labels.get("ds41.cuda_variant"):
        raw = str(labels["ds41.cuda_variant"]).strip()
        if len(raw) == 3 and raw.isdigit():
            cuda_v = f"{raw[:2]}.{raw[2]}"
        else:
            cuda_v = raw
    if cuda_v:
        out["CUDA"] = cuda_v

    mappings = [
        ("PyTorch", ("PYTORCH_VERSION", "PYTORCH_BUILD_VERSION"), ("com.nvidia.pytorch.version",)),
        ("NGC Base", ("NVIDIA_PYTORCH_VERSION",), ()),
        ("NCCL", ("NCCL_VERSION", "NV_LIBNCCL_PACKAGE_VERSION"), ("com.nvidia.nccl.version",)),
        ("cuDNN", ("CUDNN_VERSION",), ("com.nvidia.cudnn.version",)),
        ("cuBLAS", ("CUBLAS_VERSION", "NV_LIBCUBLAS_VERSION"), ("com.nvidia.cublas.version",)),
        ("TensorRT", ("TRT_VERSION",), ("com.nvidia.tensorrt.version",)),
        ("CUTLASS DSL", ("CUTLASS_DSL_VERSION",), ()),
        ("NVVM", ("NVVM_VERSION",), ("com.nvidia.nvvm.version",)),
        ("cudart", ("NV_CUDA_CUDART_VERSION",), ()),
        ("GDRCopy", ("GDRCOPY_VERSION",), ()),
        ("OpenMPI", ("OPENMPI_VERSION",), ()),
        ("DOCA", ("DOCA_VERSION",), ()),
    ]
    for display, env_keys, lbl_keys in mappings:
        val = _pick(*env_keys, from_labels=lbl_keys)
        if val:
            out[display] = val

    arch = (
        env.get("CUDAARCHS")
        or env.get("FLASHINFER_CUDA_ARCH_LIST")
        or (env.get("TORCH_CUDA_ARCH_LIST") if env.get("TORCH_CUDA_ARCH_LIST") == "12.1a" else "")
        or (f"sm_{env['MAXSMVER']}" if env.get("MAXSMVER") else "")
    )
    if arch:
        a = arch.strip()
        if a in ("121a", "12.1a"):
            a = "sm_121a"
        elif a in ("121", "12.1"):
            a = "sm_121"
        out["_arch"] = a
    return out


def _git_describe(repo_dir: Path) -> str:
    if not (repo_dir / ".git").exists():
        return ""
    rc, tag = _run_cmd(["git", "-C", str(repo_dir), "describe", "--tags", "--always"], timeout=1.5)
    if rc == 0 and tag:
        return tag.splitlines()[0].strip()
    rc2, rev = _run_cmd(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], timeout=1.5)
    return rev.splitlines()[0].strip() if (rc2 == 0 and rev) else ""


def _running_container_image(prefix: str) -> str:
    rc, out = _run_docker(["ps", "--format", "{{.Names}}\t{{.Image}}"], timeout=2.0)
    if rc != 0 or not out:
        return ""
    for ln in out.splitlines():
        if "\t" not in ln:
            continue
        name, img = ln.split("\t", 1)
        if prefix in name.lower():
            return img.strip()
    return ""


def _pick_image_ref(prefix: str, images_map: dict[str, str], running_hint: str = "", default_ref: str = "") -> str:
    if running_hint:
        running_img = _running_container_image(running_hint)
        if running_img:
            return running_img
    if default_ref and default_ref in images_map:
        return default_ref
    for ref in images_map:
        if ref.startswith(prefix):
            return ref
    return default_ref


def _read_script_default(script_path: Path, pattern: str) -> str:
    try:
        txt = script_path.read_text(encoding="utf-8", errors="replace")
        m = re.search(pattern, txt, re.MULTILINE)
        return m.group(1).strip() if m else ""
    except OSError:
        return ""


def _canonical_family(runtime: str, model: dict | None = None) -> str:
    rt = str(runtime or "").strip().lower()
    if rt.startswith("warpgrid"):
        return "warpgrid"
    if rt.startswith("vllm"):
        return "vllm"
    if rt:
        return rt
    if isinstance(model, dict):
        mid = str(model.get("id") or "").lower()
        aliases = " ".join(str(a).lower() for a in (model.get("aliases") or []))
        blob = f"{mid} {aliases}"
        port = int(model.get("port") or 0)
        if "ds41" in blob or "lossless" in blob or port == 8199:
            return "ds41-fast"
        if "mia" in blob or "tensorfold" in blob or "dsv41-tf" in blob or port == 8888:
            return "mia-dsv41"
        if "plusten" in blob or "m5f" in blob or "nemochonk-flash" in blob or "mistral-5" in blob or port == 8889:
            return "plusten-m5f"
        if "vllm" in blob or "glm-5.3" in blob or "glm53" in blob:
            return "vllm"
        if port == 8000 or "warpgrid" in blob or "deepseek-v4.1-flash" in blob or "hy4.1" in blob:
            return "warpgrid"
    return "unknown"


def _compare_node_image(image_ref: str, s1_id: str, s2_env: dict | None, multi_node: bool) -> tuple[str, str]:
    if not multi_node:
        return "", "s1_only"
    if not isinstance(s2_env, dict) or not s2_env:
        return "", "unknown"
    s2_imgs = s2_env.get("docker_images") or {}
    s2_id = str(s2_imgs.get(image_ref) or "")
    if not s2_id and ":" in image_ref:
        pref = image_ref.split(":", 1)[0] + ":"
        for ref, iid in s2_imgs.items():
            if ref.startswith(pref):
                s2_id = str(iid)
                break
    if not s1_id and not s2_id:
        return "", "unknown"
    if s1_id and s2_id:
        return s2_id, ("match" if s1_id == s2_id else "drift")
    return s2_id, "drift"


def _merge_py_packages(packages: dict[str, str], cached_pkgs: dict[str, str]) -> None:
    if not cached_pkgs:
        return
    for dist_name, label in IMAGE_PY_PACKAGES:
        ver = cached_pkgs.get(dist_name)
        if not ver:
            continue
        if label not in packages:
            packages[label] = ver


def _probe_single_family(
    family: str,
    models_in_fam: list[dict],
    node_env: dict,
    s2_env: dict | None,
    active_model: str | None,
    guide_dir: Path,
    allow_image_probe: bool,
    is_idle_fn: Callable[[], bool] | None,
) -> dict:
    model_ids = [str(m.get("id") or "") for m in models_in_fam if m.get("id")]
    is_active = bool(active_model and active_model in model_ids)
    multi_node = any(len(m.get("nodes") or []) >= 2 for m in models_in_fam)
    images_map = node_env.get("docker_images") or {}
    pkg_cache = _load_image_pkg_cache()

    if family == "ds41-fast":
        ds41_sh = guide_dir / "tools" / "ds41-fast.sh"
        ver_def = _read_script_default(ds41_sh, r'DS41_VERSION="\$\{DS41_VERSION:-([^}]+)\}"') or ""
        cuda_var = _read_script_default(ds41_sh, r'CUDA_VARIANT="\$\{DS41_CUDA_VARIANT:-([^}]+)\}"') or ""
        default_img = f"ds41-fast:{ver_def}-sm121a-cuda{cuda_var}" if (ver_def and cuda_var) else ""
        img_ref = _pick_image_ref("ds41-fast:", images_map, running_hint="ds41-fast", default_ref=default_img)
        meta = _inspect_docker_image(img_ref)
        parsed = parse_docker_image_metadata(meta)
        labels = meta.get("labels") or {}
        eng_ver = labels.get("org.opencontainers.image.version") or ver_def
        build_mode = labels.get("ds41.build_mode") or ""
        cuda_ver = parsed.get("CUDA") or (f"{cuda_var[:2]}.{cuda_var[2]}" if len(cuda_var) == 3 else cuda_var)
        s1_id = meta.get("id") or images_map.get(img_ref, "")
        s2_id, sync_st = _compare_node_image(img_ref, s1_id, s2_env, multi_node)
        pkgs = {
            "Engine": f"ds41-fast {eng_ver}".strip() + (f" ({build_mode})" if build_mode else ""),
            "CUDA": f"{cuda_ver} (bundled)" if cuda_ver else "bundled",
            "Runtime": "C++/CUDA (ds41-serve + libds41_fast.so)",
            "Offload": "NVMe io_uring",
            "Vision": "native",
        }
        return {
            "family": family,
            "label": "ds41-fast",
            "active": is_active,
            "active_model": active_model if is_active else "",
            "models": model_ids,
            "deployment": "docker",
            "engine_version": eng_ver,
            "cuda_version": cuda_ver,
            "cuda_note": "bundled (/opt/ds41-cuda-lib)",
            "arch": "sm_121a",
            "artifact": img_ref,
            "image_id": s1_id,
            "s2_image_id": s2_id,
            "nodes_sync": sync_st,
            "packages": pkgs,
            "packages_pending": False,
        }

    if family in ("mia-dsv41", "tensorfold"):
        repo_ver = _git_describe(Path.home() / "mia-dsv41-1214")
        img_ref = _pick_image_ref("tensorfold-dsv41:", images_map, running_hint="dsv41-")
        meta = _inspect_docker_image(img_ref)
        parsed = parse_docker_image_metadata(meta)
        labels = meta.get("labels") or {}
        tf_engine = labels.get("tf.engine") or "zig-dsv41"
        tf_ref = (labels.get("tf.ref") or "")[:7]
        eng_ver = repo_ver or (f"ref {tf_ref}" if tf_ref else ("installed" if img_ref else ""))
        cuda_ver = parsed.get("CUDA") or ""
        s1_id = meta.get("id") or images_map.get(img_ref, "")
        s2_id, sync_st = _compare_node_image(img_ref, s1_id, s2_env, multi_node)
        pkgs: dict[str, str] = {
            "Engine": f"TensorFold {eng_ver} ({tf_engine}" + (f" @{tf_ref}" if tf_ref else "") + ")",
        }
        for k in ("CUDA", "NVVM", "PyTorch", "NGC Base", "NCCL", "cuDNN", "cuBLAS", "TensorRT", "CUTLASS DSL", "GDRCopy", "OpenMPI", "DOCA"):
            if parsed.get(k):
                pkgs[k] = parsed[k]
        pending = False
        if s1_id:
            if s1_id in pkg_cache:
                _merge_py_packages(pkgs, (pkg_cache[s1_id] or {}).get("packages") or {})
            elif allow_image_probe:
                pending = _schedule_idle_image_pkg_probe(img_ref, s1_id, is_idle_fn=is_idle_fn)
            else:
                pending = True
        return {
            "family": family,
            "label": "TensorFold",
            "active": is_active,
            "active_model": active_model if is_active else "",
            "models": model_ids,
            "deployment": "docker",
            "engine_version": eng_ver,
            "cuda_version": cuda_ver,
            "cuda_note": "container forward-compat" if cuda_ver else "",
            "arch": parsed.get("_arch") or "sm_121",
            "artifact": img_ref,
            "image_id": s1_id,
            "s2_image_id": s2_id,
            "nodes_sync": sync_st,
            "packages": pkgs,
            "packages_pending": pending,
        }

    if family == "plusten-m5f":
        repo_ver = _git_describe(Path.home() / "plusten-m5f-tp2")
        img_ref = _pick_image_ref("m5f-plus:", images_map, running_hint="m5f-tp2")
        meta = _inspect_docker_image(img_ref)
        parsed = parse_docker_image_metadata(meta)
        eng_ver = repo_ver or ("installed" if img_ref else "")
        cuda_ver = parsed.get("CUDA") or ""
        s1_id = meta.get("id") or images_map.get(img_ref, "")
        s2_id, sync_st = _compare_node_image(img_ref, s1_id, s2_env, multi_node)
        pkgs = {"Engine": f"PlusTen m5f {eng_ver}".strip()}
        for k in ("CUDA", "PyTorch", "NGC Base", "NCCL", "cuDNN", "cuBLAS", "TensorRT", "CUTLASS DSL", "GDRCopy", "OpenMPI"):
            if parsed.get(k):
                pkgs[k] = parsed[k]
        pending = False
        if s1_id:
            if s1_id in pkg_cache:
                _merge_py_packages(pkgs, (pkg_cache[s1_id] or {}).get("packages") or {})
            elif allow_image_probe:
                pending = _schedule_idle_image_pkg_probe(img_ref, s1_id, is_idle_fn=is_idle_fn)
            else:
                pending = True
        return {
            "family": family,
            "label": "PlusTen m5f",
            "active": is_active,
            "active_model": active_model if is_active else "",
            "models": model_ids,
            "deployment": "docker",
            "engine_version": eng_ver,
            "cuda_version": cuda_ver,
            "cuda_note": "container forward-compat" if cuda_ver else "",
            "arch": parsed.get("_arch") or "sm_121a",
            "artifact": img_ref,
            "image_id": s1_id,
            "s2_image_id": s2_id,
            "nodes_sync": sync_st,
            "packages": pkgs,
            "packages_pending": pending,
        }

    if family == "warpgrid":
        wg_ver = node_env.get("warpgrid") or _read_warpgrid_version()
        s2_wg = (s2_env or {}).get("warpgrid") if isinstance(s2_env, dict) else ""
        if multi_node and s2_wg:
            sync_st = "match" if wg_ver == s2_wg else "drift"
        elif multi_node and isinstance(s2_env, dict) and s2_env:
            sync_st = "drift" if wg_ver else "unknown"
        else:
            sync_st = "s1_only" if not multi_node else "unknown"
        host_cuda = node_env.get("host_cuda") or ""
        pkgs = {
            "Engine": f"WarpGrid {wg_ver}".strip(),
            "CUDA": f"{host_cuda} (host /usr/local/cuda)" if host_cuda else "host",
        }
        if node_env.get("nvcc"):
            pkgs["nvcc"] = node_env["nvcc"]
        if node_env.get("nccl_host"):
            pkgs["NCCL"] = node_env["nccl_host"]
        if node_env.get("rdma_core"):
            pkgs["rdma-core"] = node_env["rdma_core"]
        return {
            "family": family,
            "label": "WarpGrid",
            "active": is_active,
            "active_model": active_model if is_active else "",
            "models": model_ids,
            "deployment": "native",
            "engine_version": wg_ver or "native",
            "cuda_version": host_cuda,
            "cuda_note": "host toolkit",
            "arch": "sm_121a",
            "artifact": "~/.local/share/spark-guide-warpgrid/warpgrid",
            "image_id": wg_ver,
            "s2_image_id": s2_wg or "",
            "nodes_sync": sync_st,
            "packages": pkgs,
            "packages_pending": False,
        }

    if family == "vllm":
        default_img = (
            _read_script_default(guide_dir / "cluster" / "dual-vllm.sh", r'IMAGE="\$\{VLLM_IMAGE:-([^}]+)\}"')
            or _read_script_default(guide_dir / "tools" / "glm53-vllm.sh", r'IMAGE="\$\{GLM53_IMAGE:-([^}]+)\}"')
            or "eugr/spark-vllm-b12x:latest"
        )
        img_ref = _pick_image_ref("eugr/spark-vllm-b12x:", images_map, running_hint="vllm", default_ref="")
        if not img_ref:
            img_ref = _pick_image_ref("vllm/", images_map, running_hint="vllm", default_ref=default_img)
        meta = _inspect_docker_image(img_ref)
        parsed = parse_docker_image_metadata(meta)
        cuda_ver = parsed.get("CUDA") or ""
        s1_id = meta.get("id") or images_map.get(img_ref, "")
        s2_id, sync_st = _compare_node_image(img_ref, s1_id, s2_env, multi_node)
        pkgs = {}
        pending = False
        cached_py: dict[str, str] = {}
        if s1_id:
            if s1_id in pkg_cache:
                cached_py = (pkg_cache[s1_id] or {}).get("packages") or {}
            elif allow_image_probe:
                pending = _schedule_idle_image_pkg_probe(img_ref, s1_id, is_idle_fn=is_idle_fn)
            else:
                pending = True
        eng_ver = cached_py.get("vllm") or ("docker image" if s1_id else "not pulled")
        pkgs["Engine"] = f"vLLM {eng_ver}"
        if cuda_ver:
            pkgs["CUDA"] = cuda_ver
        _merge_py_packages(pkgs, cached_py)
        for k in ("cudart", "cuBLAS", "NCCL"):
            if parsed.get(k) and k not in pkgs:
                pkgs[k] = parsed[k]
        return {
            "family": family,
            "label": "vLLM",
            "active": is_active,
            "active_model": active_model if is_active else "",
            "models": model_ids,
            "deployment": "docker",
            "engine_version": eng_ver,
            "cuda_version": cuda_ver,
            "cuda_note": "container toolkit" if cuda_ver else "",
            "arch": parsed.get("_arch") or "sm_121a",
            "artifact": img_ref,
            "image_id": s1_id,
            "s2_image_id": s2_id,
            "nodes_sync": sync_st,
            "packages": pkgs,
            "packages_pending": pending,
        }

    # Generic fallback for external, command, llamacpp, sglang, or custom runtimes
    return {
        "family": family,
        "label": family,
        "active": is_active,
        "active_model": active_model if is_active else "",
        "models": model_ids,
        "deployment": "external" if family == "external" else "custom",
        "engine_version": "",
        "cuda_version": node_env.get("host_cuda") or "",
        "cuda_note": "host toolkit" if node_env.get("host_cuda") else "",
        "arch": "",
        "artifact": "",
        "image_id": "",
        "s2_image_id": "",
        "nodes_sync": "s1_only" if not multi_node else "unknown",
        "packages": dict(node_env.get("host_ml_packages") or {}),
        "packages_pending": False,
    }


def collect_runtime_stacks(
    models: list[dict],
    node_env: dict,
    active_model: str | None = None,
    s2_env: dict | None = None,
    guide_dir: Path | None = None,
    force: bool = False,
    allow_image_probe: bool = False,
    is_idle_fn: Callable[[], bool] | None = None,
) -> list[dict]:
    """Collect per-model-runtime version stacks grouped by engine family."""
    global _RUNTIME_CACHE
    gdir = guide_dir or Path(__file__).resolve().parents[1]
    grouped: dict[str, list[dict]] = {}
    for m in models:
        if not m.get("enabled", True):
            continue
        fam = _canonical_family(m.get("runtime", ""), model=m)
        grouped.setdefault(fam, []).append(m)

    # Auto-detect locally installed/pulled runtimes even when models.json has none enabled yet
    if not grouped:
        imgs = node_env.get("docker_images") or {}
        if any(r.startswith("ds41-fast:") for r in imgs):
            grouped["ds41-fast"] = []
        if any(r.startswith("tensorfold-dsv41:") for r in imgs):
            grouped["mia-dsv41"] = []
        if any(r.startswith("m5f-plus:") for r in imgs):
            grouped["plusten-m5f"] = []
        if node_env.get("warpgrid"):
            grouped["warpgrid"] = []
        if any(r.startswith(("eugr/spark-vllm-b12x:", "vllm/")) for r in imgs):
            grouped["vllm"] = []

    cache_key = json.dumps(
        {
            "fams": {k: [m.get("id") for m in v] for k, v in grouped.items()},
            "s2_imgs": (s2_env or {}).get("docker_images") if isinstance(s2_env, dict) else None,
            "s2_wg": (s2_env or {}).get("warpgrid") if isinstance(s2_env, dict) else None,
        },
        sort_keys=True,
    )
    now = time.monotonic()
    with _RUNTIME_CACHE_LOCK:
        ts, prev_key, cached = _RUNTIME_CACHE
        if not force and cached and prev_key == cache_key and (now - ts) < RUNTIME_STACK_TTL_S:
            refreshed = []
            for item in cached:
                cp = dict(item)
                is_act = bool(active_model and active_model in (cp.get("models") or []))
                cp["active"] = is_act
                cp["active_model"] = active_model if is_act else ""
                if cp.get("packages_pending") and allow_image_probe and cp.get("image_id") and cp.get("artifact"):
                    _schedule_idle_image_pkg_probe(cp["artifact"], cp["image_id"], is_idle_fn=is_idle_fn)
                refreshed.append(cp)
            refreshed.sort(key=lambda x: (0 if x.get("active") else 1))
            return refreshed

    stacks: list[dict] = []
    for fam, fam_models in grouped.items():
        stacks.append(
            _probe_single_family(
                family=fam,
                models_in_fam=fam_models,
                node_env=node_env,
                s2_env=s2_env,
                active_model=active_model,
                guide_dir=gdir,
                allow_image_probe=allow_image_probe,
                is_idle_fn=is_idle_fn,
            )
        )

    stacks.sort(key=lambda x: (0 if x.get("active") else 1))
    with _RUNTIME_CACHE_LOCK:
        _RUNTIME_CACHE = (now, cache_key, [dict(x) for x in stacks])
    return stacks


def compute_cluster_drift(s1_env: dict, s2_env: dict | None, runtimes: list[dict]) -> tuple[list[dict], list[dict]]:
    """Compare Node 1 vs Node 2 versions and emit (drift_warnings, compat_notes)."""
    drift: list[dict] = []
    notes: list[dict] = []

    if isinstance(s2_env, dict) and s2_env:
        checks = [
            ("driver", "NVIDIA driver"),
            ("driver_cuda", "Driver max CUDA"),
            ("host_cuda", "Host CUDA toolkit"),
            ("dgx_os", "DGX OS"),
            ("kernel", "Kernel"),
            ("warpgrid", "WarpGrid binary"),
        ]
        for key, label in checks:
            v1 = str(s1_env.get(key) or "").strip()
            v2 = str(s2_env.get(key) or "").strip()
            if v1 and v2 and v1 != v2:
                drift.append({
                    "severity": "warn",
                    "scope": key,
                    "message": f"{label} mismatch: N1={v1} vs N2={v2}",
                })

        for rt in runtimes:
            if rt.get("nodes_sync") == "drift":
                s1_id = rt.get("image_id") or "missing"
                s2_id = rt.get("s2_image_id") or "missing"
                drift.append({
                    "severity": "warn",
                    "scope": f"runtime:{rt.get('family')}",
                    "message": f"{rt.get('label')} image/binary drift: N1={s1_id} vs N2={s2_id}",
                })

    drv_cuda = str(s1_env.get("driver_cuda") or "").strip()

    def _ver_tuple(v: str) -> tuple[int, ...]:
        nums = re.findall(r"\d+", v)
        return tuple(int(x) for x in nums[:2]) if nums else ()

    drv_t = _ver_tuple(drv_cuda)
    if drv_t:
        compat_rts = []
        for rt in runtimes:
            rc = str(rt.get("cuda_version") or "").strip()
            rt_t = _ver_tuple(rc)
            if rt_t and rt_t > drv_t:
                compat_rts.append(f"{rt.get('label')} ({rc})")
        if compat_rts:
            notes.append({
                "severity": "info",
                "scope": "cuda_compat",
                "message": f"Container bundled/forward-compat CUDA > driver max {drv_cuda}: {', '.join(compat_rts)}",
            })

    return drift, notes


def summarize_env(env_payload: dict) -> dict:
    """Build compact summary dict for 1s telemetry headers and /spark/cluster-mem."""
    nodes = env_payload.get("nodes") or {}
    s1 = nodes.get("s1") or nodes.get("local") or {}
    runtimes = env_payload.get("runtimes") or []
    active_rt = next((r for r in runtimes if r.get("active")), None)
    drift = env_payload.get("drift") or []
    return {
        "driver": s1.get("driver") or "",
        "driver_cuda": s1.get("driver_cuda") or "",
        "host_cuda": s1.get("host_cuda") or "",
        "nvcc": s1.get("nvcc") or "",
        "dgx_os": s1.get("dgx_os") or "",
        "active_runtime": (active_rt.get("family") if active_rt else "") or str(env_payload.get("active_runtime") or ""),
        "active_label": (active_rt.get("label") if active_rt else ""),
        "active_engine_version": (active_rt.get("engine_version") if active_rt else ""),
        "active_cuda": (active_rt.get("cuda_version") if active_rt else ""),
        "drift_count": len(drift),
        "drift_summary": drift[0]["message"] if drift else "",
    }


def collect_cluster_env(
    models: list[dict] | None = None,
    active_model: str | None = None,
    s2_env: dict | None = None,
    guide_dir: Path | None = None,
    force: bool = False,
    allow_image_probe: bool = False,
    is_idle_fn: Callable[[], bool] | None = None,
) -> dict:
    """Collect full cluster environment & per-model runtime stack payload."""
    gdir = guide_dir or Path(__file__).resolve().parents[1]
    if models is None:
        models = []
        for cand in (gdir / "gateway" / "models.json", gdir / "tools" / "models.json"):
            if cand.is_file():
                try:
                    models = json.loads(cand.read_text(encoding="utf-8")).get("models") or []
                    break
                except Exception:
                    pass

    s1_env = collect_node_env(force=force)
    runtimes = collect_runtime_stacks(
        models=models,
        node_env=s1_env,
        active_model=active_model,
        s2_env=s2_env,
        guide_dir=gdir,
        force=force,
        allow_image_probe=allow_image_probe,
        is_idle_fn=is_idle_fn,
    )
    drift, notes = compute_cluster_drift(s1_env, s2_env, runtimes)
    active_rt = next((r for r in runtimes if r.get("active")), None)

    payload = {
        "collected_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "active_model": active_model or "",
        "active_runtime": active_rt.get("family", "") if active_rt else "",
        "nodes": {
            "s1": s1_env,
            "s2": s2_env if isinstance(s2_env, dict) and s2_env else None,
        },
        "runtimes": runtimes,
        "drift": drift,
        "notes": notes,
    }
    payload["summary"] = summarize_env(payload)
    return payload


if __name__ == "__main__":
    print(json.dumps(collect_cluster_env(allow_image_probe=False), indent=2))
