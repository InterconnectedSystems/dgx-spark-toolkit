#!/usr/bin/env bash
# Install DGX Spark Cluster Telemetry & Control Deck (CLI + PyQt5 GUI + App Menu & Desktop Icon).
#
# Usage:
#   bash telemetry/install-telemetry.sh                         # Install locally on this node
#   bash telemetry/install-telemetry.sh --peer user@10.77.0.2   # Also sync & install on peer Spark + node-mem agent
#   bash telemetry/install-telemetry.sh --peer user@10.77.0.2 --ssh-key ~/.ssh/id_ed25519_spark_peer
#   bash telemetry/install-telemetry.sh --check-deps            # Check Python / PyQt5 / Rich dependencies
#   bash telemetry/install-telemetry.sh --uninstall             # Cleanly remove launchers, icon & desktop entries
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${HOME}/.config/dgx-spark-toolkit/cluster.env"
[[ -f "${ENV_FILE}" ]] && source "${ENV_FILE}" || true

PEER_TARGET=""
PEER_KEY="${SPARK_PEER_SSH_KEY:-}"
DO_UNINSTALL=0
DO_CHECK_DEPS=0
INSTALL_AGENT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --peer)
            PEER_TARGET="${2:?Missing user@host after --peer}"
            shift 2
            ;;
        --ssh-key)
            PEER_KEY="${2:?Missing path after --ssh-key}"
            shift 2
            ;;
        --with-agent)
            INSTALL_AGENT=1
            shift
            ;;
        --uninstall)
            DO_UNINSTALL=1
            shift
            ;;
        --check-deps)
            DO_CHECK_DEPS=1
            shift
            ;;
        -h|--help)
            sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

check_deps() {
    echo "Checking Python dependencies on $(hostname -s)..."
    python3 - <<'PY'
import importlib, sys
print(f"  Python: {sys.version.split()[0]}")
for mod, desc in [("PyQt5", "Desktop GUI (--gui) & multi-page PDF export"), ("rich", "Terminal dashboard (CLI mode)")]:
    try:
        importlib.import_module(mod)
        print(f"  [OK]      {mod:<8} — {desc}")
    except ImportError:
        print(f"  [MISSING] {mod:<8} — {desc}")
PY
    echo "Tip (Ubuntu/Debian): sudo apt-get install -y python3-pyqt5 python3-rich"
}

uninstall_local() {
    rm -f "${HOME}/.local/bin/spark-telemetry" \
          "${HOME}/.local/bin/spark-telemetry-gui" \
          "${HOME}/.local/bin/spark-node-mem-agent" \
          "${HOME}/.local/share/applications/spark-telemetry.desktop" \
          "${HOME}/Desktop/spark-telemetry.desktop" \
          "${HOME}/.local/share/icons/hicolor/scalable/apps/spark-telemetry.svg"
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "${HOME}/.local/share/applications" 2>/dev/null || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -f "${HOME}/.local/share/icons/hicolor" 2>/dev/null || true
    fi
    echo "PASS: Uninstalled spark-telemetry launchers and desktop icons on $(hostname -s)."
}

install_local() {
    mkdir -p "${HOME}/.local/bin" \
             "${HOME}/.local/share/applications" \
             "${HOME}/.local/share/icons/hicolor/scalable/apps"

    chmod 755 "${SCRIPT_DIR}/spark-telemetry.py" "${SCRIPT_DIR}/spark_env.py" "${SCRIPT_DIR}/node-mem-agent.py"
    ln -sf "${SCRIPT_DIR}/spark-telemetry.py" "${HOME}/.local/bin/spark-telemetry"
    ln -sf "${SCRIPT_DIR}/node-mem-agent.py" "${HOME}/.local/bin/spark-node-mem-agent"

    cat > "${HOME}/.local/bin/spark-telemetry-gui" <<'EOF'
#!/usr/bin/env bash
exec "$HOME/.local/bin/spark-telemetry" --gui "$@"
EOF
    chmod 755 "${HOME}/.local/bin/spark-telemetry-gui"

    install -m 0644 "${SCRIPT_DIR}/assets/spark-telemetry.svg" \
        "${HOME}/.local/share/icons/hicolor/scalable/apps/spark-telemetry.svg"

    local desk_app="${HOME}/.local/share/applications/spark-telemetry.desktop"
    sed "s|__HOME__|${HOME}|g" "${SCRIPT_DIR}/assets/spark-telemetry.desktop" > "${desk_app}"
    chmod 644 "${desk_app}"

    if [[ -d "${HOME}/Desktop" ]]; then
        local desk_icon="${HOME}/Desktop/spark-telemetry.desktop"
        cp "${desk_app}" "${desk_icon}"
        chmod 755 "${desk_icon}"
        if command -v gio >/dev/null 2>&1; then
            gio set "${desk_icon}" metadata::trusted true 2>/dev/null || true
        fi
    fi

    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "${HOME}/.local/share/applications" 2>/dev/null || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -f "${HOME}/.local/share/icons/hicolor" 2>/dev/null || true
    fi

    if [[ "${INSTALL_AGENT}" -eq 1 ]] && command -v systemctl >/dev/null 2>&1; then
        mkdir -p "${HOME}/.config/systemd/user"
        install -m 0644 "${SCRIPT_DIR}/systemd/spark-node-mem.service" \
            "${HOME}/.config/systemd/user/spark-node-mem.service"
        systemctl --user daemon-reload
        systemctl --user enable spark-node-mem.service
        systemctl --user restart spark-node-mem.service
        echo "PASS: Enabled and restarted spark-node-mem.service on $(hostname -s)."
    fi

    for rc in "${HOME}/.bashrc" "${HOME}/.zshrc" "${HOME}/.profile"; do
        if [[ -f "${rc}" ]]; then
            grep -q '\.local/bin' "${rc}" || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "${rc}"
        fi
    done

    if command -v loginctl >/dev/null 2>&1; then
        local linger
        linger="$(loginctl show-user "${USER}" -p Linger --value 2>/dev/null || true)"
        if [[ "${linger}" == "no" && "${INSTALL_AGENT}" -eq 1 ]]; then
            echo "Tip: Enable user linger so spark-node-mem keeps running after SSH logout:"
            echo "  sudo loginctl enable-linger ${USER}"
        fi
    fi

    echo "PASS: Installed spark-telemetry CLI + GUI launcher + icon on $(hostname -s)."
    check_deps
}

install_peer() {
    local ssh_opts=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new)
    if [[ -n "${PEER_KEY}" && -f "${PEER_KEY}" ]]; then
        ssh_opts+=(-i "${PEER_KEY}")
    fi
    echo "Syncing telemetry deck & peer node agent to ${PEER_TARGET}..."
    ssh "${ssh_opts[@]}" "${PEER_TARGET}" \
        'mkdir -p ~/dgx-spark-toolkit/telemetry/assets ~/dgx-spark-toolkit/telemetry/systemd ~/.config/dgx-spark-toolkit'
    scp "${ssh_opts[@]}" \
        "${SCRIPT_DIR}/spark-telemetry.py" \
        "${SCRIPT_DIR}/spark_env.py" \
        "${SCRIPT_DIR}/node-mem-agent.py" \
        "${SCRIPT_DIR}/install-telemetry.sh" \
        "${PEER_TARGET}:~/dgx-spark-toolkit/telemetry/"
    scp "${ssh_opts[@]}" \
        "${SCRIPT_DIR}/assets/spark-telemetry.svg" \
        "${SCRIPT_DIR}/assets/spark-telemetry.desktop" \
        "${PEER_TARGET}:~/dgx-spark-toolkit/telemetry/assets/"
    scp "${ssh_opts[@]}" \
        "${SCRIPT_DIR}/systemd/spark-node-mem.service" \
        "${PEER_TARGET}:~/dgx-spark-toolkit/telemetry/systemd/"
    if [[ -f "${ENV_FILE}" ]]; then
        scp "${ssh_opts[@]}" "${ENV_FILE}" "${PEER_TARGET}:~/.config/dgx-spark-toolkit/cluster.env"
    fi
    ssh "${ssh_opts[@]}" "${PEER_TARGET}" \
        'bash ~/dgx-spark-toolkit/telemetry/install-telemetry.sh --with-agent'
}

if [[ "${DO_CHECK_DEPS}" -eq 1 ]]; then
    check_deps
    exit 0
fi
if [[ "${DO_UNINSTALL}" -eq 1 ]]; then
    uninstall_local
    exit 0
fi

install_local
if [[ -n "${PEER_TARGET}" ]]; then
    install_peer
fi
