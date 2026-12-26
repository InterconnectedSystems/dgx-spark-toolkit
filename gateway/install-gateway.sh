#!/usr/bin/env bash
# Install DGX Spark Multi-Model Gateway & spark-switch CLI as a systemd user service.
# Usage: bash gateway/install-gateway.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${HOME}/.local/bin" "${HOME}/.config/systemd/user" "${HOME}/.config/dgx-spark-toolkit"

chmod 755 "${SCRIPT_DIR}/spark-gateway.py" "${SCRIPT_DIR}/spark-switch"
ln -sf "${SCRIPT_DIR}/spark-gateway.py" "${HOME}/.local/bin/spark-gateway"
ln -sf "${SCRIPT_DIR}/spark-switch" "${HOME}/.local/bin/spark-switch"

if [[ ! -f "${SCRIPT_DIR}/models.json" ]]; then
    cp "${SCRIPT_DIR}/models.example.json" "${SCRIPT_DIR}/models.json"
    echo "Created ${SCRIPT_DIR}/models.json from models.example.json — edit model_dir paths before switching models."
fi

install -m 0644 "${SCRIPT_DIR}/systemd/spark-gateway.service" \
    "${HOME}/.config/systemd/user/spark-gateway.service"

if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload
    echo "To start gateway: systemctl --user enable --now spark-gateway.service"
fi
echo "PASS: Installed spark-gateway & spark-switch CLI."
