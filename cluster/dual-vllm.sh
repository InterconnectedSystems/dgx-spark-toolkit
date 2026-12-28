#!/usr/bin/env bash
# Dual-Spark vLLM (Docker) controller for TP=2 FP4/FP8 models over Dual-Rail RoCE.
# Enforces loopback-only 127.0.0.1:8000, Bearer auth via read-only key mount,
# DAC IP pinning (VLLM_HOST_IP), and zero HF_TOKEN inside containers.
#
# Usage (run on Node 1):
#   bash cluster/dual-vllm.sh pull          # Pulls image & creates caches on both nodes
#   bash cluster/dual-vllm.sh start         # Starts Node 2 worker then Node 1 head
#   bash cluster/dual-vllm.sh status        # Checks containers on both nodes + /health + /v1/models
#   bash cluster/dual-vllm.sh logs [s1|s2]  # Shows recent vLLM container logs
#   bash cluster/dual-vllm.sh stop          # Saves tail logs and stops both containers cleanly
set -euo pipefail

ENV_FILE="${HOME}/.config/dgx-spark-toolkit/cluster.env"
[[ -f "${ENV_FILE}" ]] && source "${ENV_FILE}" || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${VLLM_IMAGE:-${GLM53_IMAGE:-eugr/spark-vllm-b12x:latest}}"
CONTAINER="${VLLM_CONTAINER:-vllm-glm53-fp4}"
MODEL_HOST_DIR="${MODEL_HOST_DIR:-$HOME/models/GLM-5.3-Flash-FP4-Local}"
MODEL_CTR_DIR="/models/$(basename "${MODEL_HOST_DIR}")"
SERVED_NAME="${VLLM_SERVED_NAME:-${GLM53_SERVED_NAME:-GLM-5.3-Flash}}"
HEAD_IP="${SPARK_NODE1_DAC_IP:-10.77.0.1}"
PEER_IP="${SPARK_NODE2_DAC_IP:-10.77.0.2}"
ETH_IF="${SPARK_DAC_ETH_IF0:-enp1s0f0np0}"
IB_IF="${VLLM_IB_IF:-rocep1s0f0,roceP2p1s0f0}"
VLLM_PORT="${VLLM_PORT:-8000}"
MASTER_PORT="${VLLM_MASTER_PORT:-29501}"
MAX_MODEL_LEN="${VLLM_MAX_LEN:-${GLM53_MAX_LEN:-750000}}"
MAX_NUM_SEQS="${VLLM_MAX_SEQS:-${GLM53_MAX_SEQS:-4}}"
GPU_MEM_UTIL="${VLLM_GPU_UTIL:-${GLM53_GPU_UTIL:-0.87}}"
KEY_FILE="${SPARK_KEY_PATH:-$HOME/.config/spark-local/inference.key}"
PEER_USER="${SPARK_PEER_USER:-$USER}"
PEER_KEY="${SPARK_PEER_SSH_KEY:-$HOME/.ssh/id_ed25519_spark_peer}"
PEER="${PEER_USER}@${PEER_IP}"

if [[ -n "${SPARK_NODE1_HOST:-}" && "$(hostname -s)" != "${SPARK_NODE1_HOST}" ]]; then
    echo "ERROR: Run on Node 1 (${SPARK_NODE1_HOST}); current host is $(hostname -s)." >&2
    exit 1
fi

docker_local() {
    if docker info >/dev/null 2>&1; then
        docker "$@"
    elif id -nG 2>/dev/null | grep -qw docker; then
        local q
        printf -v q '%q ' docker "$@"
        sg docker -c "${q}"
    else
        echo "ERROR: Cannot talk to Docker daemon. Add yourself to the docker group: sudo usermod -aG docker \$USER" >&2
        return 1
    fi
}

ssh_peer() {
    local opts=(-o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new)
    [[ -f "${PEER_KEY}" ]] && opts+=(-i "${PEER_KEY}")
    ssh "${opts[@]}" "${PEER}" "$@"
}

ensure_caches_local() {
    mkdir -p "$HOME/.cache/vllm" "$HOME/.cache/flashinfer" "$HOME/.triton" "$HOME/.cache/b12x"
}

run_container_args() {
    local rank="$1"
    local headless_flag=""
    local prefix="exec "
    local auth_flag=""
    if [[ "${rank}" == "1" ]]; then
        headless_flag="--headless"
    else
        prefix='export VLLM_API_KEY="$(tr -d "\r\n" < /run/secrets/inference.key)" && exec '
        auth_flag='--api-key "${VLLM_API_KEY}"'
    fi

    # Build vllm serve command (executed inside container via /bin/bash -lc)
    printf '%s' "${prefix}vllm serve ${MODEL_CTR_DIR} \
      --served-model-name ${SERVED_NAME} \
      --host 127.0.0.1 \
      --port ${VLLM_PORT} \
      --tensor-parallel-size 2 \
      --mamba-cache-mode align \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --dtype bfloat16 \
      --kv-cache-dtype fp8 \
      --quantization modelopt_mixed \
      --attention-backend B12X \
      --block-size 256 \
      --moe-backend b12x \
      --linear-backend b12x \
      --no-enable-flashinfer-autotune \
      --load-format b12x \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      --max-num-batched-tokens 4096 \
      --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":5,\"moe_backend\":\"humming\",\"attention_backend\":\"B12X\"}' \
      --reasoning-parser glm45 \
      --tool-call-parser glm47 \
      --enable-auto-tool-choice \
      --gpu-memory-utilization ${GPU_MEM_UTIL} \
      --nnodes 2 \
      --node-rank ${rank} \
      --master-addr ${HEAD_IP} \
      --master-port ${MASTER_PORT} ${headless_flag} ${auth_flag}"
}

do_pull() {
    echo "=== Staging ${IMAGE} and cache dirs (safe while DeepSeek is running) ==="
    ensure_caches_local
    docker_local pull "${IMAGE}"
    docker_local image inspect --format 'Spark 1 image: {{.RepoTags}} {{.Id}}' "${IMAGE}"

    echo "--- Pulling on Node 2 (${PEER_IP}) ---"
    ssh_peer "mkdir -p ~/.cache/vllm ~/.cache/flashinfer ~/.triton ~/.cache/b12x && (docker pull '${IMAGE}' || sg docker -c \"docker pull '${IMAGE}'\") && (docker image inspect --format 'Spark 2 image: {{.RepoTags}} {{.Id}}' '${IMAGE}' || sg docker -c \"docker image inspect --format 'Spark 2 image: {{.RepoTags}} {{.Id}}' '${IMAGE}'\")"
    echo "PASS: ${IMAGE} staged on both Spark 1 and Spark 2."
}

do_stop() {
    echo "=== Stopping ${CONTAINER} on Spark 1 and Spark 2 ==="
    local logdir="$HOME/.local/state/spark-gateway"
    mkdir -p "${logdir}"
    docker_local logs --tail 200 "${CONTAINER}" >"${logdir}/last-vllm-s1.log" 2>&1 || true
    ssh_peer "(docker logs --tail 200 '${CONTAINER}' || sg docker -c \"docker logs --tail 200 '${CONTAINER}'\")" >"${logdir}/last-vllm-s2.log" 2>&1 || true
    docker_local rm -f "${CONTAINER}" 2>/dev/null || true
    ssh_peer "(docker rm -f '${CONTAINER}' || sg docker -c \"docker rm -f '${CONTAINER}'\") 2>/dev/null || true"
    echo "Stopped ${CONTAINER} on both nodes."
}

do_start() {
    [[ -d "${MODEL_HOST_DIR}" ]] || { echo "ERROR: Missing ${MODEL_HOST_DIR}" >&2; exit 1; }
    [[ -r "${KEY_FILE}" ]] || { echo "ERROR: Missing ${KEY_FILE}" >&2; exit 1; }
    ssh_peer "test -d '${MODEL_HOST_DIR}'" || { echo "ERROR: Missing ${MODEL_HOST_DIR} on Spark 2" >&2; exit 1; }

    # Ensure any WarpGrid unit is stopped cleanly before allocating GPUs
    if [[ $(systemctl --user show warpgrid-model -p MainPID --value 2>/dev/null || echo 0) != 0 ]]; then
        echo "Stopping warpgrid-model on both nodes first..."
        bash "${SCRIPT_DIR}/warpgrid-model.sh" stop || true
    fi
    do_stop

    if ss -H -ltn "( sport = :${VLLM_PORT} or sport = :${MASTER_PORT} )" | grep -q .; then
        echo "ERROR: Port ${VLLM_PORT} or ${MASTER_PORT} is still in use." >&2
        exit 1
    fi

    ensure_caches_local
    local worker_cmd worker_cmd_q head_cmd
    worker_cmd="$(run_container_args 1)"
    printf -v worker_cmd_q '%q' "${worker_cmd}"
    head_cmd="$(run_container_args 0)"

    echo "=== 1. Starting Spark 2 worker (--node-rank 1 --headless) ==="
    ssh_peer "mkdir -p ~/.cache/vllm ~/.cache/flashinfer ~/.triton ~/.cache/b12x && bash -s" <<REMOTE
set -euo pipefail
dcmd() { if docker info >/dev/null 2>&1; then docker "\$@"; else printf -v q '%q ' docker "\$@"; sg docker -c "\$q"; fi; }
dcmd run -d --name "${CONTAINER}" \
  --privileged --gpus all --ipc host --network host --shm-size=16g \
  --ulimit nofile=1048576:1048576 --ulimit memlock=-1 --ulimit stack=67108864 \
  -e VLLM_HOST_IP="${PEER_IP}" \
  -e MN_IF_NAME="${ETH_IF}" \
  -e UCX_NET_DEVICES="${ETH_IF}" \
  -e NCCL_SOCKET_IFNAME="${ETH_IF}" \
  -e NCCL_IB_HCA="${IB_IF}" \
  -e NCCL_IB_DISABLE=0 \
  -e OMPI_MCA_btl_tcp_if_include="${ETH_IF}" \
  -e GLOO_SOCKET_IFNAME="${ETH_IF}" \
  -e TP_SOCKET_IFNAME="${ETH_IF}" \
  -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e HEAD_IP="${HEAD_IP}" \
  -e MASTER_PORT="${MASTER_PORT}" \
  -e CUTE_DSL_ARCH=sm_121a \
  -e SAFETENSORS_FAST_GPU=1 \
  -e VLLM_ENABLE_ROCE_ALLREDUCE=1 \
  -e VLLM_ROCE_ALLREDUCE_MAX_SIZE=2MB \
  -e NCCL_BUFFSIZE=1048576 \
  -e NCCL_MAX_CTAS=8 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e VLLM_USE_AOT_COMPILE=1 \
  -e VLLM_USE_MEGA_AOT_ARTIFACT=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_ENABLE_PCIE_ALLREDUCE=0 \
  -e B12X_POLICY_MODE=auto \
  -e VLLM_B12X_MOE_FP4_FORCE_A16=1 \
  -e B12X_W4A16_A4_PREFILL=1 \
  -v "${MODEL_HOST_DIR}:${MODEL_CTR_DIR}:ro" \
  -v "\$HOME/.cache/vllm:/root/.cache/vllm" \
  -v "\$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  -v "\$HOME/.triton:/root/.triton" \
  -v "\$HOME/.cache/b12x:/root/.cache/b12x" \
  --entrypoint /bin/bash \
  "${IMAGE}" -lc ${worker_cmd_q}
REMOTE

    sleep 3
    echo "=== 2. Starting Spark 1 head (--node-rank 0, 127.0.0.1:${VLLM_PORT} + Bearer auth) ==="
    docker_local run -d --name "${CONTAINER}" \
      --privileged --gpus all --ipc host --network host --shm-size=16g \
      --ulimit nofile=1048576:1048576 --ulimit memlock=-1 --ulimit stack=67108864 \
      -v "${KEY_FILE}:/run/secrets/inference.key:ro" \
      -e VLLM_HOST_IP="${HEAD_IP}" \
      -e MN_IF_NAME="${ETH_IF}" \
      -e UCX_NET_DEVICES="${ETH_IF}" \
      -e NCCL_SOCKET_IFNAME="${ETH_IF}" \
      -e NCCL_IB_HCA="${IB_IF}" \
      -e NCCL_IB_DISABLE=0 \
      -e OMPI_MCA_btl_tcp_if_include="${ETH_IF}" \
      -e GLOO_SOCKET_IFNAME="${ETH_IF}" \
      -e TP_SOCKET_IFNAME="${ETH_IF}" \
      -e NCCL_IGNORE_CPU_AFFINITY=1 \
      -e HEAD_IP="${HEAD_IP}" \
      -e MASTER_PORT="${MASTER_PORT}" \
      -e CUTE_DSL_ARCH=sm_121a \
      -e SAFETENSORS_FAST_GPU=1 \
      -e VLLM_ENABLE_ROCE_ALLREDUCE=1 \
      -e VLLM_ROCE_ALLREDUCE_MAX_SIZE=2MB \
      -e NCCL_BUFFSIZE=1048576 \
      -e NCCL_MAX_CTAS=8 \
      -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
      -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
      -e VLLM_USE_AOT_COMPILE=1 \
      -e VLLM_USE_MEGA_AOT_ARTIFACT=1 \
      -e VLLM_USE_V2_MODEL_RUNNER=1 \
      -e VLLM_ENABLE_PCIE_ALLREDUCE=0 \
      -e B12X_POLICY_MODE=auto \
      -e VLLM_B12X_MOE_FP4_FORCE_A16=1 \
      -e B12X_W4A16_A4_PREFILL=1 \
      -v "${MODEL_HOST_DIR}:${MODEL_CTR_DIR}:ro" \
      -v "$HOME/.cache/vllm:/root/.cache/vllm" \
      -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
      -v "$HOME/.triton:/root/.triton" \
      -v "$HOME/.cache/b12x:/root/.cache/b12x" \
      --entrypoint /bin/bash \
      "${IMAGE}" -lc "${head_cmd}"

    echo "Launch requested for ${SERVED_NAME} (${MAX_MODEL_LEN} ctx, TP=2, Dual-Rail RoCE, 127.0.0.1:${VLLM_PORT})."
    echo "Monitor loading with: bash cluster/dual-vllm.sh logs s1"
    echo "Check readiness with: bash cluster/dual-vllm.sh status"
}

do_status() {
    echo "=== Spark 1 ==="
    docker_local ps -a --filter "name=${CONTAINER}" --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'
    echo "=== Spark 2 ==="
    ssh_peer "(docker ps -a --filter 'name=${CONTAINER}' --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' || sg docker -c \"docker ps -a --filter 'name=${CONTAINER}' --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'\")"
    echo "=== API Health (127.0.0.1:${VLLM_PORT}) ==="
    if curl -fsS --max-time 3 "http://127.0.0.1:${VLLM_PORT}/health"; then
        echo "OK (/health 200)"
        local k
        k="$(tr -d '\r\n' < "${KEY_FILE}")"
        curl -fsS --max-time 5 -H "Authorization: Bearer ${k}" "http://127.0.0.1:${VLLM_PORT}/v1/models"
        echo ""
    else
        echo "API not ready yet (loading or stopped)."
    fi
}

do_logs() {
    case "${1:-s1}" in
        s1) docker_local logs --tail 40 "${CONTAINER}" ;;
        s2) ssh_peer "(docker logs --tail 40 '${CONTAINER}' || sg docker -c \"docker logs --tail 40 '${CONTAINER}'\")" ;;
        *) echo "Usage: $0 logs [s1|s2]" >&2; exit 2 ;;
    esac
}

case "${1:-status}" in
    pull) do_pull ;;
    start) do_start ;;
    stop) do_stop ;;
    status) do_status ;;
    logs) do_logs "${2:-s1}" ;;
    *) echo "Usage: bash $0 {pull|start|stop|status|logs [s1|s2]}" >&2; exit 2 ;;
esac
