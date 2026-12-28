#!/usr/bin/env bash
# Configure single-cable Socket-Direct Dual-Rail RDMA (MTU 9000) on a two-node DGX Spark cluster.
# Run on EACH node with sudo (after stopping active inference):
#   sudo bash cluster/optimize-cluster.sh configure-dac --role node1
#   sudo bash cluster/optimize-cluster.sh configure-dac --role node2
# To revert to single-rail MTU 1500:
#   sudo bash cluster/optimize-cluster.sh rollback-dac --role node1
set -euo pipefail

# Resolve invoking user's home even when run under sudo so cluster.env is found
USER_HOME="${HOME}"
if [[ -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]]; then
    _SUDO_HOME="$(getent passwd "${SUDO_USER}" 2>/dev/null | cut -d: -f6 || true)"
    [[ -n "${_SUDO_HOME}" ]] && USER_HOME="${_SUDO_HOME}"
fi
ENV_FILE="${SPARK_CLUSTER_ENV:-${USER_HOME}/.config/dgx-spark-toolkit/cluster.env}"
[[ -f "${ENV_FILE}" ]] && source "${ENV_FILE}" || true

HOST_SHORT="$(hostname -s)"
ETH_IF0="${SPARK_DAC_ETH_IF0:-enp1s0f0np0}"
ETH_IF1="${SPARK_DAC_ETH_IF1:-enP2p1s0f0np0}"
N1_IP1="${SPARK_NODE1_DAC_IP:-10.77.0.1}"
N2_IP1="${SPARK_NODE2_DAC_IP:-10.77.0.2}"
N1_IP2="${SPARK_NODE1_DAC_IP2:-10.77.1.1}"
N2_IP2="${SPARK_NODE2_DAC_IP2:-10.77.1.2}"
RAIL2_SUBNET="$(python3 -c 'import ipaddress, sys; print(ipaddress.ip_interface(sys.argv[1] + "/30").network)' "${N1_IP2}" 2>/dev/null || echo "${N1_IP2%.*}.0/30")"

ACTION="${1:-}"
ROLE=""
shift || true
while [[ $# -gt 0 ]]; do
    case "$1" in
        --role) ROLE="${2:?Specify node1 or node2}"; shift 2 ;;
        *) echo "ERROR: Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${ROLE}" ]]; then
    if [[ -n "${SPARK_NODE1_HOST:-}" && "${HOST_SHORT}" == "${SPARK_NODE1_HOST}" ]]; then
        ROLE="node1"
    elif [[ -n "${SPARK_NODE2_HOST:-}" && "${HOST_SHORT}" == "${SPARK_NODE2_HOST}" ]]; then
        ROLE="node2"
    fi
fi

case "${ROLE}" in
    node1)
        IP1="${N1_IP1}/30"
        IP2="${N1_IP2}/30"
        PEER1="${N2_IP1}"
        PEER2="${N2_IP2}"
        IS_SPARK1=1
        ;;
    node2)
        IP1="${N2_IP1}/30"
        IP2="${N2_IP2}/30"
        PEER1="${N1_IP1}"
        PEER2="${N1_IP2}"
        IS_SPARK1=0
        ;;
    *)
        echo "Usage: sudo bash $0 {configure-dac|rollback-dac} --role {node1|node2}" >&2
        exit 2
        ;;
esac

require_root() {
    if [[ ${EUID} -ne 0 ]]; then
        echo "ERROR: Run with sudo." >&2
        exit 1
    fi
}

configure_dac() {
    require_root
    echo "=== Configuring Dual-Rail Socket-Direct DAC (MTU 9000) on ${HOST_SHORT} ==="

    # Rail 0: ${ETH_IF0} (spark-dac) -> MTU 9000
    if nmcli -g NAME connection show | grep -qx 'spark-dac'; then
        nmcli connection modify spark-dac \
            connection.interface-name "${ETH_IF0}" \
            ethernet.mtu 9000 \
            ipv4.method manual \
            ipv4.addresses "${IP1}" \
            ipv4.never-default yes \
            ipv6.method disabled \
            connection.autoconnect yes
    else
        nmcli connection add type ethernet con-name spark-dac ifname "${ETH_IF0}" \
            ethernet.mtu 9000 \
            ipv4.method manual \
            ipv4.addresses "${IP1}" \
            ipv4.never-default yes \
            ipv6.method disabled \
            connection.autoconnect yes
    fi
    nmcli connection up spark-dac

    # Rail 1: ${ETH_IF1} (spark-dac2, 2nd PCIe function of the same DAC cable) -> MTU 9000
    if nmcli -g NAME connection show | grep -qx 'spark-dac2'; then
        nmcli connection modify spark-dac2 \
            connection.interface-name "${ETH_IF1}" \
            ethernet.mtu 9000 \
            ipv4.method manual \
            ipv4.addresses "${IP2}" \
            ipv4.never-default yes \
            ipv6.method disabled \
            connection.autoconnect yes
    else
        nmcli connection add type ethernet con-name spark-dac2 ifname "${ETH_IF1}" \
            ethernet.mtu 9000 \
            ipv4.method manual \
            ipv4.addresses "${IP2}" \
            ipv4.never-default yes \
            ipv6.method disabled \
            connection.autoconnect yes
    fi
    nmcli connection up spark-dac2

    # Allow Rail 1 on Node 1 UFW firewall
    if [[ ${IS_SPARK1} -eq 1 ]] && command -v ufw >/dev/null 2>&1 && ufw status | grep -q '^Status: active'; then
        ufw allow in on "${ETH_IF1}" from "${RAIL2_SUBNET}" comment 'Spark peer DAC rail 2'
    fi

    echo "--- Verified interfaces & RDMA GIDs on ${HOST_SHORT} ---"
    ip -br -4 addr show "${ETH_IF0}"
    ip -br -4 addr show "${ETH_IF1}"
    ip -o link show "${ETH_IF0}" | awk '{print $2, $4, $5}'
    ip -o link show "${ETH_IF1}" | awk '{print $2, $4, $5}'
    rdma link show | grep -E 'rocep1s0f0|roceP2p1s0f0' || true
    for dev in rocep1s0f0 roceP2p1s0f0; do
        echo "RoCEv2 IPv4 GIDs for ${dev}:"
        for idx in 0 1 2 3 4 5; do
            g="$(cat /sys/class/infiniband/${dev}/ports/1/gids/${idx} 2>/dev/null || true)"
            t="$(cat /sys/class/infiniband/${dev}/ports/1/gid_attrs/types/${idx} 2>/dev/null || true)"
            if [[ "${g}" == 0000:0000:0000:0000:0000:ffff:* && "${t}" == "RoCE v2" ]]; then
                echo "  gid[${idx}]=${g} (${t})"
            fi
        done
    done
    echo "PASS: ${HOST_SHORT} configured for Dual-Rail MTU 9000 (${IP1} + ${IP2})."
    echo "After configuring BOTH nodes, verify jumbo frames with:"
    echo "  ping -M do -s 8972 -c 2 ${PEER1} && ping -M do -s 8972 -c 2 ${PEER2}"
}

rollback_dac() {
    require_root
    echo "=== Reverting DAC to single-rail MTU 1500 on ${HOST_SHORT} ==="
    if nmcli -g NAME connection show | grep -qx 'spark-dac2'; then
        nmcli connection down spark-dac2 || true
        nmcli connection delete spark-dac2 || true
    fi
    if nmcli -g NAME connection show | grep -qx 'spark-dac'; then
        nmcli connection modify spark-dac ethernet.mtu 1500
        nmcli connection up spark-dac
    fi
    if [[ ${IS_SPARK1} -eq 1 ]] && command -v ufw >/dev/null 2>&1; then
        ufw delete allow in on "${ETH_IF1}" from "${RAIL2_SUBNET}" 2>/dev/null || true
    fi
    ip -br -4 addr show "${ETH_IF0}"
    ip -br -4 addr show "${ETH_IF1}"
    echo "Reverted ${HOST_SHORT} to single-rail MTU 1500."
}

case "${ACTION}" in
    configure-dac) configure_dac ;;
    rollback-dac) rollback_dac ;;
    *)
        echo "Usage: sudo bash $0 {configure-dac|rollback-dac} --role {node1|node2}" >&2
        exit 2
        ;;
esac
