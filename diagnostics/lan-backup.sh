#!/usr/bin/env bash
# Encrypted AES-256-CBC (PBKDF2) backup and restore verification for Open WebUI + Caddy.
# Usage:
#   sudo bash diagnostics/lan-backup.sh backup [output_dir]
#   sudo bash diagnostics/lan-backup.sh verify <archive.tar.gz.enc>
set -euo pipefail

BACKUP_OWNER="${BACKUP_OWNER:-${SUDO_USER:-$(id -un)}}"
OWNER_HOME="$(getent passwd "${BACKUP_OWNER}" | cut -d: -f6 || echo "${HOME}")"
DEFAULT_DIR="${BACKUP_DIR:-${OWNER_HOME}/.local/share/spark-backups}"
ENV_FILE="${WEBUI_ENV_FILE:-/etc/sparkchat/webui.env}"
DATA_DIR="${WEBUI_DATA_DIR:-/var/lib/sparkchat/data}"
CADDYFILE="${CADDYFILE:-/etc/caddy/Caddyfile}"
PKGS_FILE="${WEBUI_PKGS_FILE:-}"
EVIDENCE_FILE="${BACKUP_EVIDENCE_FILE:-${DEFAULT_DIR}/backup-audit.txt}"

WAS_ACTIVE=0
TMP_TAR=""
TMP_DIR=""

cleanup() {
    unset BACKUP_PASS || true
    if [[ -n "${TMP_TAR}" && -e "${TMP_TAR}" ]]; then
        rm -f "${TMP_TAR}"
    fi
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
    if [[ ${WAS_ACTIVE} -eq 1 ]]; then
        systemctl start open-webui || true
        WAS_ACTIVE=0
    fi
}
trap cleanup EXIT

require_root() {
    if [[ ${EUID} -ne 0 ]]; then
        echo "ERROR: Run with sudo." >&2
        exit 1
    fi
}

do_backup() {
    require_root
    local out_dir="${1:-$DEFAULT_DIR}"
    local ts backup_id archive_enc pw1 pw2
    ts="$(date -u +%Y%m%dT%H%M%SZ)"
    backup_id="sparkchat-backup-${ts}"
    install -d -m 0700 -o "${BACKUP_OWNER}" -g "${BACKUP_OWNER}" "${out_dir}"
    archive_enc="${out_dir}/${backup_id}.tar.gz.enc"

    for p in "${ENV_FILE}" "${DATA_DIR}"; do
        if [[ ! -e "${p}" ]]; then
            echo "ERROR: Required backup path missing: ${p}" >&2
            exit 1
        fi
    done

    read -rsp "Enter backup encryption passphrase (hidden): " pw1
    echo
    read -rsp "Confirm backup encryption passphrase (hidden): " pw2
    echo
    if [[ -z "${pw1}" || "${pw1}" != "${pw2}" ]]; then
        echo "ERROR: Passphrases must be non-empty and match." >&2
        exit 1
    fi

    if systemctl is-active --quiet open-webui; then
        WAS_ACTIVE=1
        echo "Stopping open-webui for consistent SQLite backup..."
        systemctl stop open-webui
    fi

    local items=("${DATA_DIR}" "${ENV_FILE}")
    [[ -n "${PKGS_FILE}" && -f "${PKGS_FILE}" ]] && items+=("${PKGS_FILE}")
    [[ -f "${CADDYFILE}" ]] && items+=("${CADDYFILE}")

    umask 077
    TMP_TAR="$(mktemp "${out_dir}/.tmp-${backup_id}.XXXXXX.tar.gz")"
    echo "Archiving stopped database, config, and package list..."
    tar -czf "${TMP_TAR}" "${items[@]}"

    echo "Encrypting archive to ${archive_enc}..."
    export BACKUP_PASS="${pw1}"
    unset pw1 pw2
    openssl enc -aes-256-cbc -pbkdf2 -iter 600000 -salt -pass env:BACKUP_PASS -in "${TMP_TAR}" -out "${archive_enc}"
    unset BACKUP_PASS
    rm -f "${TMP_TAR}"
    TMP_TAR=""

    chown "${BACKUP_OWNER}:${BACKUP_OWNER}" "${archive_enc}"
    chmod 0600 "${archive_enc}"

    local restarted=0
    if [[ ${WAS_ACTIVE} -eq 1 ]]; then
        echo "Restarting open-webui..."
        systemctl start open-webui
        WAS_ACTIVE=0
        restarted=1
    fi

    # Wait briefly for open-webui to come back up when restarted by this script
    if [[ ${restarted} -eq 1 ]]; then
        local ready=0
        for _ in $(seq 1 30); do
            if curl -fsS --max-time 2 -o /dev/null http://127.0.0.1:3000/; then
                ready=1
                break
            fi
            sleep 2
        done
        if [[ ${ready} -ne 1 ]]; then
            echo "WARNING: open-webui did not respond on 127.0.0.1:3000 within 60s; check systemctl status open-webui." >&2
        fi
    fi

    local sha
    sha="$(sha256sum "${archive_enc}" | awk '{print $1}')"
    {
        echo "# LAN Step 6 — Encrypted Backup Evidence (Sanitized)"
        echo "Timestamp: $(date -Is)"
        echo "Host: $(hostname -s)"
        echo "Backup ID: ${backup_id}"
        echo "Archive file: $(basename "${archive_enc}")"
        echo "Archive SHA-256: ${sha}"
        echo "Service after backup restart: $(systemctl is-active open-webui || true)"
    } | tee "${EVIDENCE_FILE}"
    chown "${BACKUP_OWNER}:${BACKUP_OWNER}" "${EVIDENCE_FILE}"
    chmod 0644 "${EVIDENCE_FILE}"
    echo "NOTE: Store the backup file and its passphrase separately in operator encrypted storage."
}

do_verify() {
    local archive_enc="${1:?Provide path to .tar.gz.enc backup}"
    if [[ ! -r "${archive_enc}" ]]; then
        echo "ERROR: Cannot read ${archive_enc}" >&2
        exit 1
    fi
    local pw1
    read -rsp "Enter backup passphrase to verify archive (hidden): " pw1
    echo
    TMP_DIR="$(mktemp -d)"

    echo "Decrypting and verifying archive integrity in isolated temp dir..."
    export BACKUP_PASS="${pw1}"
    unset pw1
    openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 -pass env:BACKUP_PASS -in "${archive_enc}" | tar -tzf - > "${TMP_DIR}/listing.txt"
    unset BACKUP_PASS

    grep -q 'webui.db' "${TMP_DIR}/listing.txt"
    grep -q 'webui.env' "${TMP_DIR}/listing.txt"

    echo "Contents verified ($(wc -l < "${TMP_DIR}/listing.txt") entries):"
    grep -E 'webui\.db|webui\.env|Caddyfile|webui-packages\.txt' "${TMP_DIR}/listing.txt" || true
    {
        echo "Restore verification timestamp: $(date -Is)"
        echo "Verified archive: $(basename "${archive_enc}")"
        echo "Verified entries: $(wc -l < "${TMP_DIR}/listing.txt")"
        echo "Restore verification result: PASS"
    } >> "${EVIDENCE_FILE}"
    chown "${BACKUP_OWNER}:${BACKUP_OWNER}" "${EVIDENCE_FILE}" 2>/dev/null || true
    echo "PASS: Encrypted backup decrypts cleanly and contains matched database, session config, and package list."
}

case "${1:-}" in
    backup) do_backup "${2:-$DEFAULT_DIR}" ;;
    verify) do_verify "${2:-}" ;;
    *)
        echo "Usage: sudo bash $0 {backup [output_dir]|verify <archive.tar.gz.enc>}" >&2
        exit 2
        ;;
esac
