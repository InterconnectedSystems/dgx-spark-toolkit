#!/usr/bin/env bash
# Automated secret & personal-data hygiene audit for the public repo and release ZIP.
# Usage:
#   bash scripts/pii-audit.sh
#   PII_AUDIT_EXTRA="myhost|myuser" bash scripts/pii-audit.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAIL=0

BASE_PATTERNS='BEGIN (OPENSSH|RSA|EC|PRIVATE) PRIVATE KEY|/home/[a-zA-Z0-9._-]+|(ghp_|gho_|hf_|sk-)[A-Za-z0-9]{16,}|192\.168\.[0-9]+\.[0-9]+'
if [[ -n "${PII_AUDIT_EXTRA:-}" ]]; then
    COMBINED="${BASE_PATTERNS}|${PII_AUDIT_EXTRA}"
else
    COMBINED="${BASE_PATTERNS}"
fi

scan_dir() {
    local target="$1"
    local label="$2"
    echo "=== Scanning ${label} ==="
    local hits
    hits="$(grep -rnEI \
        --exclude-dir='.git' \
        --exclude-dir='dist' \
        --exclude-dir='__pycache__' \
        --exclude='pii-audit.sh' \
        --binary-files=without-match \
        "${COMBINED}" "${target}" || true)"
    # Allow example LAN IP in verify-lan.py usage docstring (192.168.1.50)
    hits="$(printf '%s\n' "${hits}" | grep -v '192\.168\.1\.50' | sed '/^$/d' || true)"
    if [[ -n "${hits}" ]]; then
        echo "FAIL: Forbidden pattern(s) found in ${label}:"
        echo "${hits}"
        FAIL=1
    else
        echo "PASS: Zero forbidden patterns in ${label}."
    fi
}

scan_dir "${REPO_DIR}" "working tree"

for z in "${REPO_DIR}"/dist/*.zip; do
    [[ -f "${z}" ]] || continue
    TMPZ="$(mktemp -d)"
    unzip -q "${z}" -d "${TMPZ}"
    scan_dir "${TMPZ}" "ZIP archive $(basename "${z}")"
    rm -rf "${TMPZ}"
done

if [[ "${FAIL}" -ne 0 ]]; then
    echo "AUDIT FAILED — fix findings before committing or publishing!" >&2
    exit 1
fi
echo "ALL PII & SECRET AUDITS PASSED."
