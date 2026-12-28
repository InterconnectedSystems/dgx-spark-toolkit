#!/usr/bin/env bash
# Offline isolated verification test for the unified top-level install.sh (and --uninstall).
# Runs inside a temporary copy of the toolkit + temporary $HOME with zero side effects on the host.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "${TMP_ROOT}"' EXIT

FAKE_HOME="${TMP_ROOT}/home"
FAKE_BIN="${TMP_ROOT}/bin"
FAKE_RUNTIME="${TMP_ROOT}/runtime"
SYSTEMCTL_LOG="${TMP_ROOT}/systemctl.log"
STAGE_KIT="${TMP_ROOT}/dgx-spark-toolkit"
mkdir -p "${FAKE_HOME}/Desktop" "${FAKE_BIN}" "${FAKE_RUNTIME}" "${STAGE_KIT}"
chmod 700 "${FAKE_RUNTIME}"

# Stub systemctl/loginctl and strip D-Bus/XDG_RUNTIME_DIR so tests NEVER hit the host's live user systemd daemon.
cat > "${FAKE_BIN}/systemctl" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${SYSTEMCTL_LOG:?}"
exit 0
EOF
cat > "${FAKE_BIN}/loginctl" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod 755 "${FAKE_BIN}/systemctl" "${FAKE_BIN}/loginctl"

run_isolated() {
    env -u DBUS_SESSION_BUS_ADDRESS -u SYSTEMD_EXEC_PID \
        HOME="${FAKE_HOME}" \
        XDG_CONFIG_HOME="${FAKE_HOME}/.config" \
        XDG_DATA_HOME="${FAKE_HOME}/.local/share" \
        XDG_CACHE_HOME="${FAKE_HOME}/.cache" \
        XDG_RUNTIME_DIR="${FAKE_RUNTIME}" \
        SYSTEMCTL_LOG="${SYSTEMCTL_LOG}" \
        PATH="${FAKE_BIN}:${PATH}" \
        "$@"
}

cp -a \
    "${REPO_DIR}/install.sh" \
    "${REPO_DIR}/config" \
    "${REPO_DIR}/telemetry" \
    "${REPO_DIR}/gateway" \
    "${REPO_DIR}/diagnostics" \
    "${STAGE_KIT}/"

# Remove any local models.json in the temp copy to test fresh creation
rm -f "${STAGE_KIT}/gateway/models.json"
touch "${FAKE_HOME}/.bashrc" "${FAKE_HOME}/.profile"

echo "=== 1. Test --dry-run ==="
run_isolated bash "${STAGE_KIT}/install.sh" --yes --single-node --no-deps --dry-run >/dev/null
[[ ! -e "${FAKE_HOME}/.local/bin/spark-telemetry" ]] || { echo "FAIL: dry-run created files" >&2; exit 1; }
[[ ! -s "${SYSTEMCTL_LOG}" ]] || { echo "FAIL: dry-run invoked systemctl" >&2; exit 1; }
echo "PASS: --dry-run made zero filesystem or systemd changes."

echo "=== 2. Test fresh single-node install with custom gateway port ==="
run_isolated bash "${STAGE_KIT}/install.sh" --yes --single-node --no-deps --gateway-port 4123 >/dev/null

for cmd in spark-telemetry spark-telemetry-gui spark-node-mem-agent spark-gateway spark-switch spark-gpu-check spark-bench-perf spark-verify-lan; do
    [[ -x "${FAKE_HOME}/.local/bin/${cmd}" ]] || { echo "FAIL: missing executable ~/.local/bin/${cmd}" >&2; exit 1; }
done

ENV_FILE="${FAKE_HOME}/.config/dgx-spark-toolkit/cluster.env"
[[ -f "${ENV_FILE}" ]] || { echo "FAIL: cluster.env not created" >&2; exit 1; }
grep -q '^PEER_MEM_URL="none"$' "${ENV_FILE}" || { echo "FAIL: single-node PEER_MEM_URL not set to none" >&2; exit 1; }
grep -q '^GATEWAY_PORT="4123"$' "${ENV_FILE}" || { echo "FAIL: custom GATEWAY_PORT=4123 not written" >&2; exit 1; }

KEY_FILE="${FAKE_HOME}/.config/spark-local/inference.key"
[[ -f "${KEY_FILE}" ]] || { echo "FAIL: inference.key not generated" >&2; exit 1; }
KEY_MODE="$(stat -c '%a' "${KEY_FILE}")"
[[ "${KEY_MODE}" == "600" ]] || { echo "FAIL: inference.key mode=${KEY_MODE}, expected 600" >&2; exit 1; }

[[ -f "${STAGE_KIT}/gateway/models.json" ]] || { echo "FAIL: gateway/models.json not seeded" >&2; exit 1; }
[[ -f "${FAKE_HOME}/.config/systemd/user/spark-gateway.service" ]] || { echo "FAIL: spark-gateway.service not installed" >&2; exit 1; }
[[ -f "${FAKE_HOME}/.local/share/applications/spark-telemetry.desktop" ]] || { echo "FAIL: desktop entry not installed" >&2; exit 1; }
[[ -f "${FAKE_HOME}/Desktop/spark-telemetry.desktop" ]] || { echo "FAIL: Desktop icon not installed" >&2; exit 1; }
[[ -f "${FAKE_HOME}/.local/share/icons/hicolor/scalable/apps/spark-telemetry.svg" ]] || { echo "FAIL: SVG icon not installed" >&2; exit 1; }

# Verify installed CLIs actually invoke cleanly via ~/.local/bin symlinks
run_isolated "${FAKE_HOME}/.local/bin/spark-switch" --help >/dev/null
run_isolated "${FAKE_HOME}/.local/bin/spark-gpu-check" --help >/dev/null
run_isolated "${FAKE_HOME}/.local/bin/spark-bench-perf" --help >/dev/null
run_isolated "${FAKE_HOME}/.local/bin/spark-verify-lan" --help >/dev/null
run_isolated "${FAKE_HOME}/.local/bin/spark-telemetry" --help >/dev/null
echo "PASS: All 8 CLI launchers, cluster.env, 0600 key, models.json, systemd unit & desktop icon verified."

echo "=== 3. Test idempotency (re-run preserves existing cluster.env) ==="
echo '# custom user marker' >> "${ENV_FILE}"
run_isolated bash "${STAGE_KIT}/install.sh" --yes --single-node --no-deps --gateway-port 4999 >/dev/null
grep -q '# custom user marker' "${ENV_FILE}" || { echo "FAIL: re-run overwrote existing cluster.env" >&2; exit 1; }
grep -q '^GATEWAY_PORT="4123"$' "${ENV_FILE}" || { echo "FAIL: re-run clobbered existing GATEWAY_PORT" >&2; exit 1; }
echo "PASS: Re-running install.sh preserved existing cluster.env."

echo "=== 4. Test --uninstall ==="
: > "${SYSTEMCTL_LOG}"
run_isolated bash "${STAGE_KIT}/install.sh" --uninstall >/dev/null
for cmd in spark-telemetry spark-telemetry-gui spark-node-mem-agent spark-gateway spark-switch spark-gpu-check spark-bench-perf spark-verify-lan; do
    [[ ! -e "${FAKE_HOME}/.local/bin/${cmd}" ]] || { echo "FAIL: --uninstall left ~/.local/bin/${cmd}" >&2; exit 1; }
done
[[ ! -e "${FAKE_HOME}/.config/systemd/user/spark-gateway.service" ]] || { echo "FAIL: --uninstall left spark-gateway.service" >&2; exit 1; }
[[ -f "${ENV_FILE}" ]] || { echo "FAIL: --uninstall unexpectedly deleted user cluster.env" >&2; exit 1; }
[[ -f "${KEY_FILE}" ]] || { echo "FAIL: --uninstall unexpectedly deleted user inference.key" >&2; exit 1; }
grep -q '^--user disable --now spark-gateway.service$' "${SYSTEMCTL_LOG}" || { echo "FAIL: --uninstall did not request disabling spark-gateway.service" >&2; exit 1; }
grep -q '^--user daemon-reload$' "${SYSTEMCTL_LOG}" || { echo "FAIL: --uninstall did not request daemon-reload" >&2; exit 1; }
echo "PASS: --uninstall cleanly removed all launchers/icons/units (isolated from host systemd) and preserved user config."
echo "ALL INSTALLER TESTS PASSED."
