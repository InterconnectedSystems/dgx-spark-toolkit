#!/usr/bin/env bash
# Unified one-command installer for the DGX Spark Cluster Toolkit.
#
# Installs:
#   - Python dependencies (python3-rich + optional python3-pyqt5 on Debian/Ubuntu/DGX OS)
#   - ~/.config/dgx-spark-toolkit/cluster.env (single-node or dual-node, preserves existing)
#   - Telemetry Deck (spark-telemetry SSH TUI + PyQt5 GUI + desktop icon + optional peer node agent)
#   - Multi-Model Gateway (spark-gateway + spark-switch + 0600 API key + systemd user unit)
#   - Diagnostics CLIs (spark-gpu-check, spark-bench-perf, spark-verify-lan)
#
# Usage:
#   bash install.sh                                         # Interactive guided install
#   bash install.sh --yes                                   # Non-interactive single-node install
#   bash install.sh --yes --peer user@10.77.0.2             # Dual-node install + peer sync
#   bash install.sh --peer user@10.77.0.2 --ssh-key ~/.ssh/id_ed25519_spark_peer
#   bash install.sh --gateway-port 4100 --enable-gateway    # Custom gateway port + enable unit
#   bash install.sh --no-deps --no-gui                      # SSH-only install without apt
#   bash install.sh --no-gateway                            # Telemetry + diagnostics only
#   bash install.sh --uninstall                             # Remove launchers, icons & user units
#   bash install.sh --dry-run                               # Preview actions without modifying system
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${HOME}/.config/dgx-spark-toolkit"
ENV_FILE="${ENV_DIR}/cluster.env"

ASSUME_YES=0
SINGLE_NODE=""
PEER_TARGET=""
PEER_KEY=""
GATEWAY_PORT=""
SKIP_DEPS=0
SKIP_GUI=0
SKIP_GATEWAY=0
ENABLE_GATEWAY=0
ENABLE_LINGER=0
DO_UNINSTALL=0
DRY_RUN=0

usage() {
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -y|--yes)
            ASSUME_YES=1
            shift
            ;;
        --single-node)
            SINGLE_NODE="1"
            shift
            ;;
        --peer)
            PEER_TARGET="${2:?Missing user@host after --peer}"
            SINGLE_NODE="0"
            shift 2
            ;;
        --ssh-key)
            PEER_KEY="${2:?Missing path after --ssh-key}"
            shift 2
            ;;
        --gateway-port)
            GATEWAY_PORT="${2:?Missing port number after --gateway-port}"
            if ! [[ "${GATEWAY_PORT}" =~ ^[0-9]+$ ]] || (( GATEWAY_PORT < 1 || GATEWAY_PORT > 65535 )); then
                echo "ERROR: Invalid --gateway-port: ${GATEWAY_PORT}" >&2
                exit 1
            fi
            shift 2
            ;;
        --no-deps)
            SKIP_DEPS=1
            shift
            ;;
        --no-gui)
            SKIP_GUI=1
            shift
            ;;
        --no-gateway)
            SKIP_GATEWAY=1
            shift
            ;;
        --enable-gateway)
            ENABLE_GATEWAY=1
            shift
            ;;
        --enable-linger)
            ENABLE_LINGER=1
            shift
            ;;
        --uninstall)
            DO_UNINSTALL=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            echo "Run 'bash install.sh --help' for usage." >&2
            exit 1
            ;;
    esac
done

is_tty() {
    [[ -t 0 && -t 1 ]]
}

prompt_yn() {
    local question="$1"
    local default_ans="$2" # y or n
    if [[ "${ASSUME_YES}" -eq 1 ]] || ! is_tty; then
        [[ "${default_ans}" == "y" ]]
        return
    fi
    local hint="[Y/n]"
    [[ "${default_ans}" == "n" ]] && hint="[y/N]"
    local reply=""
    read -r -p "${question} ${hint} " reply || true
    reply="${reply:-${default_ans}}"
    [[ "${reply,,}" == y* ]]
}

run_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] $*"
        return 0
    fi
    "$@"
}

uninstall_all() {
    echo "=== Uninstalling DGX Spark Cluster Toolkit ==="
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] bash ${SCRIPT_DIR}/telemetry/install-telemetry.sh --uninstall"
        echo "[dry-run] disable/remove spark-gateway.service and spark-node-mem.service"
        echo "[dry-run] remove ~/.local/bin/spark-{gateway,switch,gpu-check,bench-perf,verify-lan}"
        return 0
    fi

    if [[ -f "${SCRIPT_DIR}/telemetry/install-telemetry.sh" ]]; then
        bash "${SCRIPT_DIR}/telemetry/install-telemetry.sh" --uninstall
    fi

    if command -v systemctl >/dev/null 2>&1; then
        for unit in spark-gateway.service spark-node-mem.service; do
            systemctl --user disable --now "${unit}" 2>/dev/null || true
            rm -f "${HOME}/.config/systemd/user/${unit}"
        done
        systemctl --user daemon-reload 2>/dev/null || true
    fi

    rm -f "${HOME}/.local/bin/spark-gateway" \
          "${HOME}/.local/bin/spark-switch" \
          "${HOME}/.local/bin/spark-gpu-check" \
          "${HOME}/.local/bin/spark-bench-perf" \
          "${HOME}/.local/bin/spark-verify-lan"

    echo "PASS: Uninstalled DGX Spark Cluster Toolkit launchers, icons, and systemd user units."
    echo "Note: Preserved user config & keys in:"
    echo "  - ${ENV_FILE}"
    echo "  - ${HOME}/.config/spark-local/inference.key"
    echo "  - ${SCRIPT_DIR}/gateway/models.json"
    echo "Delete those manually if you want a full purge."
}

if [[ "${DO_UNINSTALL}" -eq 1 ]]; then
    uninstall_all
    exit 0
fi

echo "============================================================"
echo "  DGX Spark Cluster Toolkit — Unified Installer"
echo "============================================================"

# Interactive wizard when running on a terminal without explicit mode flags
if [[ "${ASSUME_YES}" -eq 0 ]] && is_tty; then
    if [[ -z "${SINGLE_NODE}" && -z "${PEER_TARGET}" ]]; then
        if prompt_yn "Do you have a second DGX Spark peer node to link?" "n"; then
            SINGLE_NODE="0"
            read -r -p "Peer SSH target (e.g. ${USER}@10.77.0.2): " PEER_TARGET || true
            if [[ -n "${PEER_TARGET}" && -z "${PEER_KEY}" ]]; then
                local_default_key="${HOME}/.ssh/id_ed25519_spark_peer"
                if [[ -f "${local_default_key}" ]]; then
                    read -r -p "SSH key path [${local_default_key}]: " PEER_KEY || true
                    PEER_KEY="${PEER_KEY:-${local_default_key}}"
                else
                    read -r -p "SSH key path (leave blank for default SSH config): " PEER_KEY || true
                fi
            fi
        else
            SINGLE_NODE="1"
        fi
    fi

    if [[ -z "${GATEWAY_PORT}" && "${SKIP_GATEWAY}" -eq 0 && ! -f "${ENV_FILE}" ]]; then
        read -r -p "Gateway loopback port [4000]: " _port_in || true
        if [[ -n "${_port_in}" ]]; then
            if ! [[ "${_port_in}" =~ ^[0-9]+$ ]] || (( _port_in < 1 || _port_in > 65535 )); then
                echo "ERROR: Invalid port: ${_port_in}" >&2
                exit 1
            fi
            GATEWAY_PORT="${_port_in}"
        fi
    fi
fi

# Default to single-node when non-interactive and no --peer was supplied
if [[ -z "${SINGLE_NODE}" ]]; then
    if [[ -n "${PEER_TARGET}" ]]; then
        SINGLE_NODE="0"
    else
        SINGLE_NODE="1"
    fi
fi

# 1. Python dependencies (rich + optional PyQt5)
install_deps() {
    if [[ "${SKIP_DEPS}" -eq 1 ]]; then
        echo "[1/5] Skipping Python dependency installation (--no-deps)."
        return 0
    fi
    echo "[1/5] Checking Python dependencies..."
    local missing_apt=()
    if ! python3 -c 'import rich' >/dev/null 2>&1; then
        missing_apt+=(python3-rich)
    fi
    if [[ "${SKIP_GUI}" -eq 0 ]] && ! python3 -c 'import PyQt5' >/dev/null 2>&1; then
        missing_apt+=(python3-pyqt5)
    fi
    if [[ "${#missing_apt[@]}" -eq 0 ]]; then
        echo "  All required Python packages are already installed."
        return 0
    fi

    if command -v apt-get >/dev/null 2>&1; then
        echo "  Missing Debian/Ubuntu packages: ${missing_apt[*]}"
        if prompt_yn "  Install ${missing_apt[*]} via sudo apt-get?" "y"; then
            if [[ "${EUID}" -eq 0 ]]; then
                run_cmd apt-get update -qq
                run_cmd apt-get install -y "${missing_apt[@]}"
            elif command -v sudo >/dev/null 2>&1; then
                run_cmd sudo apt-get update -qq
                run_cmd sudo apt-get install -y "${missing_apt[@]}"
            else
                echo "  WARN: sudo not found; install manually: apt-get install -y ${missing_apt[*]}"
            fi
        else
            echo "  Skipped apt install. You can install later with:"
            echo "    sudo apt-get install -y ${missing_apt[*]}"
        fi
    else
        echo "  Non-Debian platform detected; install optional Python packages with:"
        echo "    python3 -m pip install --user rich PyQt5"
    fi
}

# 2. Bootstrap ~/.config/dgx-spark-toolkit/cluster.env (never overwrites existing)
bootstrap_cluster_env() {
    echo "[2/5] Configuring ${ENV_FILE}..."
    if [[ -f "${ENV_FILE}" ]]; then
        echo "  Preserved existing ${ENV_FILE}."
        return 0
    fi
    local local_host
    local_host="$(hostname -s 2>/dev/null || echo spark-node1)"
    local peer_host_ip="10.77.0.2"
    local peer_user="${USER:-recon}"
    if [[ -n "${PEER_TARGET}" ]]; then
        if [[ "${PEER_TARGET}" == *@* ]]; then
            peer_user="${PEER_TARGET%@*}"
            peer_host_ip="${PEER_TARGET#*@}"
        else
            peer_host_ip="${PEER_TARGET}"
        fi
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] create ${ENV_FILE} (single_node=${SINGLE_NODE}, gateway_port=${GATEWAY_PORT:-4000})"
        return 0
    fi

    mkdir -p "${ENV_DIR}"
    cp "${SCRIPT_DIR}/config/cluster.env.example" "${ENV_FILE}"
    chmod 600 "${ENV_FILE}"

    python3 - "${ENV_FILE}" "${local_host}" "${SINGLE_NODE}" "${peer_user}" "${peer_host_ip}" "${PEER_KEY}" "${GATEWAY_PORT}" <<'PY'
import re, sys
from pathlib import Path

env_path = Path(sys.argv[1])
local_host, single_node, peer_user, peer_ip, peer_key, gw_port = sys.argv[2:8]
txt = env_path.read_text(encoding="utf-8")

def set_var(text: str, key: str, val: str) -> str:
    pat = re.compile(rf'^{re.escape(key)}=.*$', re.MULTILINE)
    repl = f'{key}="{val}"'
    return pat.sub(repl, text) if pat.search(text) else text + f'\n{repl}\n'

txt = set_var(txt, "SPARK_NODE1_HOST", local_host)
if single_node == "1":
    txt = set_var(txt, "PEER_MEM_URL", "none")
else:
    txt = set_var(txt, "SPARK_PEER_USER", peer_user)
    if peer_ip:
        txt = set_var(txt, "SPARK_NODE2_DAC_IP", peer_ip)
    if peer_key:
        txt = set_var(txt, "SPARK_PEER_SSH_KEY", peer_key)

if gw_port:
    txt = set_var(txt, "GATEWAY_PORT", gw_port)

env_path.write_text(txt, encoding="utf-8")
PY
    if [[ "${SINGLE_NODE}" == "1" ]]; then
        echo "  Created ${ENV_FILE} (single-node mode, PEER_MEM_URL=\"none\")."
    else
        echo "  Created ${ENV_FILE} (dual-node mode, peer=${PEER_TARGET})."
    fi
}

# 3. Telemetry Deck (CLI + SSH TUI + PyQt5 GUI + Desktop icon + optional peer sync)
install_telemetry() {
    echo "[3/5] Installing Telemetry & Control Deck..."
    local args=()
    if [[ -n "${PEER_TARGET}" ]]; then
        args+=(--peer "${PEER_TARGET}")
        if [[ -n "${PEER_KEY}" ]]; then
            args+=(--ssh-key "${PEER_KEY}")
        fi
    fi
    run_cmd bash "${SCRIPT_DIR}/telemetry/install-telemetry.sh" "${args[@]}"
}

# 4. Multi-Model Gateway & spark-switch CLI
install_gateway() {
    if [[ "${SKIP_GATEWAY}" -eq 1 ]]; then
        echo "[4/5] Skipping Multi-Model Gateway (--no-gateway)."
        return 0
    fi
    echo "[4/5] Installing Multi-Model Gateway & spark-switch..."
    run_cmd bash "${SCRIPT_DIR}/gateway/install-gateway.sh"

    if [[ "${ENABLE_GATEWAY}" -eq 1 ]] && command -v systemctl >/dev/null 2>&1; then
        run_cmd systemctl --user enable --now spark-gateway.service || \
            echo "  WARN: Could not start spark-gateway.service right now (start later with: systemctl --user enable --now spark-gateway.service)"
    fi

    if [[ "${ENABLE_LINGER}" -eq 1 ]] && command -v loginctl >/dev/null 2>&1; then
        if [[ "${EUID}" -eq 0 ]]; then
            run_cmd loginctl enable-linger "${USER}" || true
        elif command -v sudo >/dev/null 2>&1; then
            run_cmd sudo loginctl enable-linger "${USER}" || true
        fi
    fi
}

# 5. Diagnostics CLI symlinks
install_diagnostics() {
    echo "[5/5] Installing Diagnostics CLI tools into ~/.local/bin..."
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] symlink spark-gpu-check, spark-bench-perf, spark-verify-lan -> ~/.local/bin/"
        return 0
    fi
    mkdir -p "${HOME}/.local/bin"
    chmod 755 \
        "${SCRIPT_DIR}/diagnostics/spark-gpu-check" \
        "${SCRIPT_DIR}/diagnostics/bench-perf.py" \
        "${SCRIPT_DIR}/diagnostics/verify-lan.py"
    ln -sf "${SCRIPT_DIR}/diagnostics/spark-gpu-check" "${HOME}/.local/bin/spark-gpu-check"
    ln -sf "${SCRIPT_DIR}/diagnostics/bench-perf.py" "${HOME}/.local/bin/spark-bench-perf"
    ln -sf "${SCRIPT_DIR}/diagnostics/verify-lan.py" "${HOME}/.local/bin/spark-verify-lan"
    echo "  Installed: spark-gpu-check, spark-bench-perf, spark-verify-lan"
}

install_deps
bootstrap_cluster_env
install_telemetry
install_gateway
install_diagnostics

echo ""
echo "============================================================"
echo "  Installation Complete!"
echo "============================================================"
if [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ ":${PATH}:" != *":${HOME}/.local/bin:"* ]]; then
        echo "Activate PATH in your current shell (already added to ~/.bashrc / ~/.profile):"
        echo '  export PATH="$HOME/.local/bin:$PATH"'
        echo ""
    fi
    echo "Quick commands:"
    echo "  spark-telemetry          # Interactive SSH Terminal UI (auto-detects local servers)"
    echo "  spark-telemetry --gui    # Desktop GUI (on local display / VNC)"
    if [[ "${SKIP_GATEWAY}" -eq 0 ]]; then
        echo "  spark-switch status      # Check gateway & model status"
        echo "  systemctl --user enable --now spark-gateway.service"
    fi
    echo "  spark-gpu-check          # Verify GB10 boost clocks & thermals"
    echo "  spark-bench-perf --help  # Controlled tok/s & TTFT benchmark"
    echo ""
    echo "Config files:"
    echo "  Cluster settings: ${ENV_FILE}"
    if [[ "${SKIP_GATEWAY}" -eq 0 ]]; then
        echo "  Model registry:   ${SCRIPT_DIR}/gateway/models.json"
    fi
    echo ""
    echo "To uninstall cleanly at any time:"
    echo "  bash ${SCRIPT_DIR}/install.sh --uninstall"
fi
