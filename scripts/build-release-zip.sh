#!/usr/bin/env bash
# Build the downloadable release ZIP bundle + SHA-256 checksum in dist/.
# Usage: bash scripts/build-release-zip.sh [version]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-v1.1.1}"
OUT_DIR="${REPO_DIR}/dist"
ARCHIVE_NAME="dgx-spark-toolkit-${VERSION}.zip"
ARCHIVE_PATH="${OUT_DIR}/${ARCHIVE_NAME}"
STAGE_ROOT="$(mktemp -d)"
trap 'rm -rf "${STAGE_ROOT}"' EXIT

STAGE_DIR="${STAGE_ROOT}/dgx-spark-toolkit"
mkdir -p "${OUT_DIR}" "${STAGE_DIR}"

cp -a \
    "${REPO_DIR}/README.md" \
    "${REPO_DIR}/LICENSE" \
    "${REPO_DIR}/install.sh" \
    "${REPO_DIR}/config" \
    "${REPO_DIR}/telemetry" \
    "${REPO_DIR}/gateway" \
    "${REPO_DIR}/cluster" \
    "${REPO_DIR}/diagnostics" \
    "${REPO_DIR}/docs" \
    "${REPO_DIR}/scripts" \
    "${STAGE_DIR}/"

# Scrub any bytecode caches or local untracked config files from staging
find "${STAGE_DIR}" -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find "${STAGE_DIR}" -type f \( -name '*.pyc' -o -name '*.pyo' -o -name 'cluster.env' -o -name 'models.json' -o -name '*.key' -o -name '*.enc' \) -delete 2>/dev/null || true

rm -f "${ARCHIVE_PATH}" "${ARCHIVE_PATH}.sha256"
(
    cd "${STAGE_ROOT}"
    zip -rq "${ARCHIVE_PATH}" "dgx-spark-toolkit"
)
(
    cd "${OUT_DIR}"
    sha256sum "${ARCHIVE_NAME}" > "${ARCHIVE_NAME}.sha256"
)

echo "Built: ${ARCHIVE_PATH} ($(du -h "${ARCHIVE_PATH}" | awk '{print $1}'))"
cat "${ARCHIVE_PATH}.sha256"
