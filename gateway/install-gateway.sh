#!/usr/bin/env bash
# Install DGX Spark Multi-Model Gateway & spark-switch CLI as a systemd user service.
# Usage: bash gateway/install-gateway.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${HOME}/.config/dgx-spark-toolkit/cluster.env"
[[ -f "${ENV_FILE}" ]] && source "${ENV_FILE}" || true

KEY_FILE="${SPARK_KEY_PATH:-${HOME}/.config/spark-local/inference.key}"

mkdir -p "${HOME}/.local/bin" "${HOME}/.config/systemd/user" "${HOME}/.config/dgx-spark-toolkit"

chmod 755 "${SCRIPT_DIR}/spark-gateway.py" "${SCRIPT_DIR}/spark-switch"
ln -sf "${SCRIPT_DIR}/spark-gateway.py" "${HOME}/.local/bin/spark-gateway"
ln -sf "${SCRIPT_DIR}/spark-switch" "${HOME}/.local/bin/spark-switch"

# Bootstrap a local 0600 API key if one does not already exist
if [[ ! -f "${KEY_FILE}" ]]; then
    mkdir -p "$(dirname "${KEY_FILE}")"
    chmod 700 "$(dirname "${KEY_FILE}")"
    (
        umask 077
        python3 -c 'import secrets; print(secrets.token_hex(32))' > "${KEY_FILE}"
    )
    chmod 600 "${KEY_FILE}"
    echo "Generated local gateway API key at ${KEY_FILE} (mode 0600)."
fi

if [[ ! -f "${SCRIPT_DIR}/models.json" ]]; then
    cp "${SCRIPT_DIR}/models.example.json" "${SCRIPT_DIR}/models.json"
    echo "Created ${SCRIPT_DIR}/models.json from models.example.json (all template models start disabled)."
    echo "Edit ${SCRIPT_DIR}/models.json to point to your model directories or already-running servers, and set \"enabled\": true."
fi

install -m 0644 "${SCRIPT_DIR}/systemd/spark-gateway.service" \
    "${HOME}/.config/systemd/user/spark-gateway.service"

# Ensure ~/.local/bin is on PATH for bash/zsh login & interactive shells
for rc in "${HOME}/.bashrc" "${HOME}/.zshrc" "${HOME}/.profile"; do
    if [[ -f "${rc}" ]]; then
        grep -q '\.local/bin' "${rc}" || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "${rc}"
    fi
done

if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload 2>/dev/null || true
    echo "To start gateway: systemctl --user enable --now spark-gateway.service"
fi

if command -v loginctl >/dev/null 2>&1; then
    linger="$(loginctl show-user "${USER}" -p Linger --value 2>/dev/null || true)"
    if [[ "${linger}" == "no" ]]; then
        echo "Tip: Enable user linger so spark-gateway keeps running after SSH logout:"
        echo "  sudo loginctl enable-linger ${USER}"
    fi
fi

echo "PASS: Installed spark-gateway & spark-switch CLI."
echo "Note: Open a new shell or run 'export PATH=\"\$HOME/.local/bin:\$PATH\"' if spark-switch is not yet on PATH."
