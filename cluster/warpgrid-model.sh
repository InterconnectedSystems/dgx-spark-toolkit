#!/usr/bin/env bash
# Managed WarpGrid launcher/stopper for approved models in tools/models.json.
# Supports TP=1 (Spark 1 only) and TP=2 (Spark 1 + Spark 2 over Dual-Rail RoCE).
# Enforces loopback-only 127.0.0.1:8000, Bearer auth via --api-key-file, and zero HF_TOKEN.
#
# Usage (invoked by spark-gateway or operator on Spark 1):
#   bash tools/warpgrid-model.sh start <model-id>
#   bash tools/warpgrid-model.sh stop
#   bash tools/warpgrid-model.sh status
set -euo pipefail
umask 077

ENV_FILE="${HOME}/.config/dgx-spark-toolkit/cluster.env"
[[ -f "${ENV_FILE}" ]] && source "${ENV_FILE}" || true

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGISTRY="${SPARK_MODELS_FILE:-${REPO_DIR}/gateway/models.json}"
[[ -f "${REGISTRY}" ]] || REGISTRY="${REPO_DIR}/gateway/models.example.json"
WARPGRID_DIR="${WARPGRID_DIR:-$HOME/.local/share/spark-guide-warpgrid}"
WARPGRID_BIN="${WARPGRID_DIR}/warpgrid"
NCCL_LIB="${WARPGRID_NCCL_LIB:-$HOME/.local/share/spark-runtime/nccl-2.28.9/usr/lib/aarch64-linux-gnu/libnccl.so.2}"
KEY_FILE="${SPARK_KEY_PATH:-$HOME/.config/spark-local/inference.key}"
UNIT="warpgrid-model"
HEAD_IP="${SPARK_NODE1_DAC_IP:-10.77.0.1}"
PEER_IP="${SPARK_NODE2_DAC_IP:-10.77.0.2}"
ETH_IF="${SPARK_DAC_ETH_IF0:-enp1s0f0np0}"
PEER_USER="${SPARK_PEER_USER:-$USER}"
PEER_KEY="${SPARK_PEER_SSH_KEY:-$HOME/.ssh/id_ed25519_spark_peer}"
PEER=(ssh -oBatchMode=yes -oConnectTimeout=5 -oStrictHostKeyChecking=accept-new)
[[ -f "${PEER_KEY}" ]] && PEER+=(-i "${PEER_KEY}")
PEER+=("${PEER_USER}@${PEER_IP}")

if [[ -n "${SPARK_NODE1_HOST:-}" && "$(hostname -s)" != "${SPARK_NODE1_HOST}" ]]; then
    echo "ERROR: Run on Node 1 (${SPARK_NODE1_HOST}); current host is $(hostname -s)." >&2
    exit 1
fi

stop_unit() {
    if [[ $(systemctl --user show "${UNIT}" -p MainPID --value 2>/dev/null || echo 0) != 0 ]]; then
        systemctl --user stop "${UNIT}" || true
    fi
    if "${PEER[@]}" 'true' >/dev/null 2>&1; then
        "${PEER[@]}" "if [ \"\$(systemctl --user show ${UNIT} -p MainPID --value 2>/dev/null || echo 0)\" != 0 ]; then systemctl --user stop ${UNIT}; fi" || true
    fi
}

load_profile() {
    local target="$1"
    python3 - "${REGISTRY}" "${target}" <<'PY'
import json, shlex, sys
reg_path, target = sys.argv[1], sys.argv[2]
data = json.load(open(reg_path, "r", encoding="utf-8"))
for m in data.get("models", []):
    names = [m["id"], m.get("backend_model_id", "")] + list(m.get("aliases", []))
    if target in names:
        if m.get("runtime") not in ("warpgrid-tp1", "warpgrid-tp2"):
            sys.exit(f"Model {target} is runtime {m.get('runtime')}, not warpgrid-tp1/tp2")
        fields = {
            "M_ID": m["id"],
            "M_SERVED": m["backend_model_id"],
            "M_RUNTIME": m["runtime"],
            "M_RECIPE": m["recipe"],
            "M_DIR": m["model_dir"],
            "M_PORT": str(m.get("port", 8000)),
            "M_SEQ": str(m.get("context_length", 131072)),
            "M_SLOTS": str(m.get("max_slots", 4)),
            "M_CHUNK": str(m.get("max_chunk", 2048)),
            "M_DRAFT_K": str(m.get("draft_k", 0)),
        }
        for k, v in fields.items():
            print(f"{k}={shlex.quote(v)}")
        sys.exit(0)
sys.exit(f"Unknown model: {target}")
PY
}

case "${1:-status}" in
    stop)
        stop_unit
        echo "Stopped ${UNIT} on cluster."
        ;;
    status)
        echo "Node 1 ${UNIT}: $(systemctl --user is-active "${UNIT}" 2>/dev/null || true)"
        if "${PEER[@]}" 'true' >/dev/null 2>&1; then
            echo "Node 2 ${UNIT}: $("${PEER[@]}" "systemctl --user is-active ${UNIT} 2>/dev/null || true")"
        fi
        ;;
    start)
        model_id="${2:-}"
        [[ -n "${model_id}" ]] || { echo "Usage: $0 start <model-id>" >&2; exit 2; }
        eval "$(load_profile "${model_id}")"

        [[ -x "${WARPGRID_BIN}" ]] || { echo "ERROR: Missing ${WARPGRID_BIN}" >&2; exit 1; }
        [[ -d "${M_DIR}" ]] || { echo "ERROR: Missing model dir ${M_DIR}" >&2; exit 1; }
        [[ -r "${KEY_FILE}" ]] || { echo "ERROR: Missing ${KEY_FILE}" >&2; exit 1; }
        [[ -f "${WARPGRID_DIR}/${M_RECIPE}" ]] || { echo "ERROR: Missing recipe ${M_RECIPE}" >&2; exit 1; }

        stop_unit
        if ss -H -ltn "( sport = :${M_PORT} )" | grep -q .; then
            echo "ERROR: Port ${M_PORT} is still in use." >&2
            exit 1
        fi

        if [[ "${M_RUNTIME}" == "warpgrid-tp1" ]]; then
            systemd-run --user --collect --unit="${UNIT}" \
                --property=LimitNOFILE=65536 \
                --working-directory="${WARPGRID_DIR}" \
                -E "WARPGRID_BIN=${WARPGRID_BIN}" \
                -E "MODEL_DIR=${M_DIR}" \
                -E "SERVED_MODEL_NAME=${M_SERVED}" \
                -E "HOST=127.0.0.1" \
                -E "PORT=${M_PORT}" \
                -E "MAX_SLOTS=${M_SLOTS}" \
                -E "MAX_SEQ_LEN=${M_SEQ}" \
                -E "MAX_SEQ=${M_SEQ}" \
                -E "MAX_CHUNK=${M_CHUNK}" \
                -E "DRAFT_K=${M_DRAFT_K}" \
                -E "DFLASH2_DIR=" \
                bash "${WARPGRID_DIR}/${M_RECIPE}" \
                --host 127.0.0.1 --api-key-file "${KEY_FILE}"
            echo "Started ${M_SERVED} (TP=1 on Spark 1, 127.0.0.1:${M_PORT})."
        else
            [[ -r "${NCCL_LIB}" ]] || { echo "ERROR: Missing ${NCCL_LIB}" >&2; exit 1; }
            if ss -H -ltn '( sport = :29500 )' | grep -q .; then
                echo "ERROR: Port 29500 is still in use." >&2
                exit 1
            fi
            "${PEER[@]}" 'true' >/dev/null 2>&1 || { echo "ERROR: Node 2 (${PEER_IP}) unreachable via SSH." >&2; exit 1; }
            ip route get "${PEER_IP}" | grep -q "dev ${ETH_IF}" || { echo "ERROR: Peer route not on DAC (${ETH_IF})." >&2; exit 1; }
            "${PEER[@]}" "test -x '${WARPGRID_BIN}' && test -d '${M_DIR}' && test -r '${NCCL_LIB}'"

            # Start Rank 0 on Node 1 first so TP_MASTER binds before Rank 1 connects
            systemd-run --user --collect --unit="${UNIT}" \
                --property=LimitNOFILE=65536 \
                --working-directory="${WARPGRID_DIR}" \
                -E "WARPGRID_BIN=${WARPGRID_BIN}" \
                -E "WARPGRID_NCCL_LIB=${NCCL_LIB}" \
                -E "NCCL_SOCKET_IFNAME=${ETH_IF}" \
                -E "NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0" \
                -E "NCCL_IB_GID_INDEX=3" \
                -E "TP_RANK=0" \
                -E "TP_MASTER=${HEAD_IP}:29500" \
                -E "MODEL_DIR=${M_DIR}" \
                -E "SERVED_MODEL_NAME=${M_SERVED}" \
                -E "HOST=127.0.0.1" \
                -E "PORT=${M_PORT}" \
                -E "MAX_SLOTS=${M_SLOTS}" \
                -E "MAX_SEQ_LEN=${M_SEQ}" \
                -E "MAX_SEQ=${M_SEQ}" \
                -E "MAX_CHUNK=${M_CHUNK}" \
                -E "DRAFT_K=${M_DRAFT_K}" \
                -E "DFLASH2_DIR=" \
                bash "${WARPGRID_DIR}/${M_RECIPE}" \
                --host 127.0.0.1 --api-key-file "${KEY_FILE}"

            # Start Rank 1 on Node 2
            if ! "${PEER[@]}" "systemd-run --user --collect --unit=${UNIT} \
                --property=LimitNOFILE=65536 \
                --working-directory='${WARPGRID_DIR}' \
                -E 'WARPGRID_BIN=${WARPGRID_BIN}' \
                -E 'WARPGRID_NCCL_LIB=${NCCL_LIB}' \
                -E 'NCCL_SOCKET_IFNAME=${ETH_IF}' \
                -E 'NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0' \
                -E 'NCCL_IB_GID_INDEX=3' \
                -E 'TP_RANK=1' \
                -E 'TP_MASTER=${HEAD_IP}:29500' \
                -E 'MODEL_DIR=${M_DIR}' \
                -E 'SERVED_MODEL_NAME=${M_SERVED}' \
                -E 'MAX_SLOTS=${M_SLOTS}' \
                -E 'MAX_SEQ_LEN=${M_SEQ}' \
                -E 'MAX_SEQ=${M_SEQ}' \
                -E 'MAX_CHUNK=${M_CHUNK}' \
                -E 'DRAFT_K=${M_DRAFT_K}' \
                -E 'DFLASH2_DIR=' \
                bash '${WARPGRID_DIR}/${M_RECIPE}'"; then
                systemctl --user stop "${UNIT}" || true
                echo "ERROR: Failed to launch Rank 1 on Spark 2; rolled back Rank 0." >&2
                exit 1
            fi
            echo "Started ${M_SERVED} (TP=2 on Spark 1 + Spark 2, 127.0.0.1:${M_PORT})."
        fi
        ;;
    *)
        echo "Usage: bash $0 {start <model-id>|stop|status}" >&2
        exit 2
        ;;
esac
