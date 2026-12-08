#!/usr/bin/env bash
# One-time NetworkManager setup for Unitree G1 EDU (192.168.123.99/24) + Wi-Fi priority + automatic fallback,
# while strictly protecting camera 10GbE NIC `enp130s0f1` (192.168.100.1/24, MTU 9000).
#
# Modes:
#   1) Automatic smart mode (DEFAULT — run ONCE, never need manual scripts again):
#        sudo bash scripts/setup_g1_robot_network.sh
#      After running once, the system automatically handles all cases across reboots & cable swaps:
#        - Wi-Fi ON  -> Wi-Fi is preferred for Internet & SSH (metric 50, Wi-Fi power-save disabled).
#        - Wi-Fi OFF -> Automatically falls back to `enp131s0` campus DHCP for Internet & SSH (metric 200).
#        - `enp131s0` plugged into wall/switch -> Gets DHCP + keeps 192.168.123.99/24 (both SSH IPs work simultaneously).
#        - `enp131s0` plugged directly into G1 -> Detects no DHCP in 4s and auto-switches to pure static 192.168.123.99/24.
#   2) Dual-IP only:      sudo bash scripts/setup_g1_robot_network.sh --mode dual-ip --iface enp131s0
#   3) Dedicated G1 only: sudo bash scripts/setup_g1_robot_network.sh --mode dedicated --iface enp131s0
#   4) Restore plain DHCP:sudo bash scripts/setup_g1_robot_network.sh --mode restore-dhcp --iface enp131s0
set -euo pipefail

MODE="auto"
IFACE="enp131s0"
CIDR="192.168.123.99/24"
CAM_IFACE="enp130s0f1"
ROBOT_IP="192.168.123.161"
ORIN_IP="192.168.123.164"
NM_CONF_FILE="/etc/NetworkManager/conf.d/90-g1-wifi-priority.conf"
NM_DISP_FILE="/etc/NetworkManager/dispatcher.d/90-g1-smart-net"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --iface) IFACE="$2"; shift 2 ;;
    --ip) CIDR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "${IFACE}" == "${CAM_IFACE}" ]]; then
  echo "Refusing to modify camera 10GbE interface ${CAM_IFACE} (reserved for 192.168.100.1/24 MTU 9000)." >&2
  exit 1
fi

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run with sudo: sudo bash scripts/setup_g1_robot_network.sh --mode ${MODE} --iface ${IFACE}" >&2
  exit 1
fi

if ! ip link show "${IFACE}" >/dev/null 2>&1; then
  echo "Interface ${IFACE} does not exist. Available interfaces:" >&2
  ip -br addr >&2
  exit 1
fi

HOST_IP="${CIDR%/*}"

if [[ "${MODE}" == "auto" ]]; then
  STATIC_PROFILE="g1-robot-${IFACE}"
  DHCP_PROFILE="$(nmcli -g GENERAL.CONNECTION device show "${IFACE}" 2>/dev/null || true)"
  if [[ -z "${DHCP_PROFILE}" || "${DHCP_PROFILE}" == "--" || "${DHCP_PROFILE}" == "${STATIC_PROFILE}" ]]; then
    if nmcli -g NAME connection show | grep -qxF "Wired connection 2"; then
      DHCP_PROFILE="Wired connection 2"
    else
      DHCP_PROFILE="lan-dhcp-${IFACE}"
    fi
  fi

  echo "[1/4] Installing NetworkManager Wi-Fi priority & anti-powersave policy (${NM_CONF_FILE})..."
  cat > "${NM_CONF_FILE}" <<EOF
# Managed by setup_g1_robot_network.sh (--mode auto)
[connectivity]
enabled=false

[connection-g1-wifi-priority]
match-device=type:wifi
ipv4.route-metric=50
wifi.powersave=2

[device-g1-${IFACE}]
match-device=interface-name:${IFACE}
carrier-wait-timeout=1500
EOF
  chmod 0644 "${NM_CONF_FILE}"

  echo "[2/4] Installing automatic source-routing & cable-swap dispatcher (${NM_DISP_FILE})..."
  cat > "${NM_DISP_FILE}" <<EOF
#!/usr/bin/env bash
# Managed by setup_g1_robot_network.sh (--mode auto)
# 1) Keeps per-interface source routing tables so SSH works simultaneously on Wi-Fi & Ethernet.
# 2) Resets DHCP retry state whenever G1 direct cable is unplugged so wall DHCP works immediately.
DEV="\${1:-}"
ACTION="\${2:-}"
ETH_IFACE="${IFACE}"
DHCP_CONN="${DHCP_PROFILE}"
STATIC_CONN="${STATIC_PROFILE}"

sync_source_route() {
  local dev="\$1" table="\$2" prio="\$3"
  while ip -4 rule del priority "\${prio}" 2>/dev/null; do :; done
  ip -4 route flush table "\${table}" 2>/dev/null || true
  local gw src
  gw="\$(ip -4 route show default dev "\${dev}" 2>/dev/null | awk '/via/ {for(i=1;i<=NF;i++) if(\$i=="via"){print \$(i+1); exit}}')"
  [[ -z "\${gw}" ]] && return 0
  src="\$(ip -4 route get "\${gw}" oif "\${dev}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i=="src"){print \$(i+1); exit}}')"
  [[ -z "\${src}" ]] && return 0
  while read -r line; do
    [[ -n "\${line}" ]] && ip -4 route replace \${line} dev "\${dev}" table "\${table}" 2>/dev/null || true
  done < <(ip -4 route show dev "\${dev}" proto kernel scope link 2>/dev/null)
  ip -4 route replace default via "\${gw}" dev "\${dev}" src "\${src}" table "\${table}" 2>/dev/null || true
  ip -4 rule add priority "\${prio}" from "\${src}/32" table "\${table}" 2>/dev/null || true
}

if [[ "\${DEV}" == "\${ETH_IFACE}" ]]; then
  case "\${ACTION}" in
    up|dhcp4-change|reapply)
      sync_source_route "\${DEV}" 131 32131
      ;;
    down)
      while ip -4 rule del priority 32131 2>/dev/null; do :; done
      ip -4 route flush table 131 2>/dev/null || true
      if [[ "\${CONNECTION_ID:-}" == "\${STATIC_CONN}" ]]; then
        (nmcli connection modify "\${DHCP_CONN}" connection.autoconnect yes >/dev/null 2>&1 || true) &
      fi
      ;;
  esac
elif [[ "\${DEV}" == wl* ]]; then
  case "\${ACTION}" in
    up|dhcp4-change|reapply)
      sync_source_route "\${DEV}" 132 32132
      ;;
    down)
      while ip -4 rule del priority 32132 2>/dev/null; do :; done
      ip -4 route flush table 132 2>/dev/null || true
      ;;
  esac
fi
exit 0
EOF
  chown root:root "${NM_DISP_FILE}"
  chmod 0755 "${NM_DISP_FILE}"

  # Pre-seed source routes right now BEFORE metric change so active SSH on Ethernet never drops
  "${NM_DISP_FILE}" "${IFACE}" up || true
  for WDEV in $(nmcli -t -f DEVICE,TYPE,STATE device status | awk -F: '$2=="wifi" && $3=="connected"{print $1}'); do
    "${NM_DISP_FILE}" "${WDEV}" up || true
  done

  nmcli general reload

  echo "[3/4] Setting Wi-Fi to primary route (metric 50, power-save off)..."
  while IFS=: read -r WIFI_DEV WIFI_TYPE WIFI_STATE WIFI_CONN; do
    if [[ "${WIFI_TYPE}" == "wifi" && -n "${WIFI_CONN}" && "${WIFI_CONN}" != "--" ]]; then
      nmcli connection modify "${WIFI_CONN}" ipv4.route-metric 50 || true
      if [[ "${WIFI_STATE}" == "connected" ]]; then
        nmcli device reapply "${WIFI_DEV}" || true
        "${NM_DISP_FILE}" "${WIFI_DEV}" reapply || true
      fi
      nmcli connection modify "${WIFI_CONN}" 802-11-wireless.powersave 2 || true
    fi
  done < <(nmcli -t -f DEVICE,TYPE,STATE,CONNECTION device status 2>/dev/null || true)

  echo "[4/4] Configuring auto-switching profiles on ${IFACE}:"
  echo "      - Priority 20 '${DHCP_PROFILE}': Campus DHCP (4s detect, metric 200 backup) + ${CIDR}"
  echo "      - Priority 10 '${STATIC_PROFILE}': Direct G1 fallback (${CIDR} static, no DHCP retries)"
  if nmcli -g NAME connection show | grep -qxF "${DHCP_PROFILE}"; then
    nmcli connection modify "${DHCP_PROFILE}" \
      ipv4.method auto ipv4.dhcp-timeout 4 ipv4.may-fail no ipv4.route-metric 200 \
      ipv4.addresses "${CIDR}" ipv4.never-default no \
      ipv6.method link-local ipv6.may-fail yes
  else
    nmcli connection add type ethernet con-name "${DHCP_PROFILE}" ifname "${IFACE}" \
      autoconnect yes connection.autoconnect-priority 20 connection.autoconnect-retries 1 \
      ipv4.method auto ipv4.dhcp-timeout 4 ipv4.may-fail no ipv4.route-metric 200 \
      ipv4.addresses "${CIDR}" ipv4.never-default no \
      ipv6.method link-local ipv6.may-fail yes
  fi

  if nmcli -g NAME connection show | grep -qxF "${STATIC_PROFILE}"; then
    nmcli connection modify "${STATIC_PROFILE}" connection.interface-name "${IFACE}" \
      connection.autoconnect yes connection.autoconnect-priority 10 \
      ipv4.method manual ipv4.addresses "${CIDR}" ipv4.never-default yes \
      ipv6.method ignore 802-3-ethernet.mtu 1500
  else
    nmcli connection add type ethernet con-name "${STATIC_PROFILE}" ifname "${IFACE}" \
      autoconnect yes connection.autoconnect-priority 10 \
      ipv4.method manual ipv4.addresses "${CIDR}" ipv4.never-default yes \
      ipv6.method ignore 802-3-ethernet.mtu 1500
  fi

  ACTIVE_ETH_CONN="$(nmcli -g GENERAL.CONNECTION device show "${IFACE}" 2>/dev/null || true)"
  if [[ "${ACTIVE_ETH_CONN}" == "${DHCP_PROFILE}" ]]; then
    nmcli device reapply "${IFACE}" || true
    "${NM_DISP_FILE}" "${IFACE}" reapply || true
  fi
  if ! ip -4 addr show dev "${IFACE}" | grep -qF "${HOST_IP}/"; then
    ip addr add "${CIDR}" dev "${IFACE}" 2>/dev/null || true
  fi
  nmcli connection modify "${DHCP_PROFILE}" connection.interface-name "${IFACE}" \
    connection.autoconnect yes connection.autoconnect-priority 20 connection.autoconnect-retries 1 || true
elif [[ "${MODE}" == "dual-ip" ]]; then
  CONN_NAME="$(nmcli -g GENERAL.CONNECTION device show "${IFACE}" 2>/dev/null || true)"
  if [[ -n "${CONN_NAME}" && "${CONN_NAME}" != "--" ]]; then
    EXISTING="$(nmcli -g ipv4.addresses connection show "${CONN_NAME}" || true)"
    if [[ "${EXISTING}" != *"${HOST_IP}"* ]]; then
      echo "[1/2] Persisting secondary IPv4 ${CIDR} on NetworkManager profile '${CONN_NAME}' (${IFACE})..."
      nmcli connection modify "${CONN_NAME}" +ipv4.addresses "${CIDR}"
    else
      echo "[1/2] Secondary IPv4 ${CIDR} already persisted in '${CONN_NAME}'."
    fi
  fi
  echo "[2/2] Ensuring ${CIDR} is active on ${IFACE} without dropping existing DHCP lease/SSH..."
  ip link set dev "${IFACE}" up
  if ! ip -4 addr show dev "${IFACE}" | grep -qF "${HOST_IP}/"; then
    ip addr add "${CIDR}" dev "${IFACE}"
  fi
elif [[ "${MODE}" == "dedicated" ]]; then
  PROFILE="g1-robot-${IFACE}"
  # Disable Wi-Fi power saving on any active wireless link so SSH over Wi-Fi does not stall/drop
  while IFS=: read -r WIFI_DEV WIFI_TYPE WIFI_STATE WIFI_CONN; do
    if [[ "${WIFI_TYPE}" == "wifi" && "${WIFI_STATE}" == "connected" && -n "${WIFI_CONN}" ]]; then
      CUR_PS="$(nmcli -g 802-11-wireless.powersave connection show "${WIFI_CONN}" 2>/dev/null || true)"
      if [[ "${CUR_PS}" != "2 (disable)" && "${CUR_PS}" != "2" ]]; then
        echo "[0/2] Disabling Wi-Fi power-save on '${WIFI_CONN}' (${WIFI_DEV}) to keep SSH stable..."
        nmcli connection modify "${WIFI_CONN}" 802-11-wireless.powersave 2 || true
      fi
    fi
  done < <(nmcli -t -f DEVICE,TYPE,STATE,CONNECTION device status 2>/dev/null || true)

  echo "[1/2] Configuring dedicated NetworkManager profile '${PROFILE}' on ${IFACE} (${CIDR}, MTU 1500)..."
  if nmcli -g NAME connection show | grep -qxF "${PROFILE}"; then
    nmcli connection modify "${PROFILE}" connection.interface-name "${IFACE}" \
      connection.autoconnect yes connection.autoconnect-priority 100 \
      ipv4.method manual ipv4.addresses "${CIDR}" ipv4.never-default yes 802-3-ethernet.mtu 1500
  else
    nmcli connection add type ethernet con-name "${PROFILE}" ifname "${IFACE}" \
      autoconnect yes connection.autoconnect-priority 100 \
      ipv4.method manual ipv4.addresses "${CIDR}" ipv4.never-default yes 802-3-ethernet.mtu 1500
  fi
  CARRIER="$(cat "/sys/class/net/${IFACE}/carrier" 2>/dev/null || echo 0)"
  if [[ "${CARRIER}" == "1" ]]; then
    echo "[2/2] Link carrier detected on ${IFACE}; activating '${PROFILE}'..."
    nmcli connection up "${PROFILE}"
  else
    echo "[2/2] No link carrier on ${IFACE} yet (wall cable unplugged or G1 powered off)."
    echo "      Disconnecting old profile on ${IFACE}; '${PROFILE}' (${CIDR}) will auto-activate as soon as G1 powers on."
    nmcli device disconnect "${IFACE}" >/dev/null 2>&1 || true
    ip link set dev "${IFACE}" up || true
  fi
elif [[ "${MODE}" == "restore-dhcp" ]]; then
  PROFILE="g1-robot-${IFACE}"
  rm -f "${NM_CONF_FILE}" "${NM_DISP_FILE}"
  while ip -4 rule del priority 32131 2>/dev/null; do :; done
  while ip -4 rule del priority 32132 2>/dev/null; do :; done
  ip -4 route flush table 131 2>/dev/null || true
  ip -4 route flush table 132 2>/dev/null || true
  nmcli general reload || true
  if nmcli -g NAME connection show | grep -qxF "${PROFILE}"; then
    echo "[1/2] Disabling auto-connect on '${PROFILE}'..."
    nmcli connection modify "${PROFILE}" connection.autoconnect no
    nmcli connection down "${PROFILE}" >/dev/null 2>&1 || true
  fi
  echo "[2/2] Reconnecting ${IFACE} via DHCP..."
  nmcli device connect "${IFACE}"
  ip -4 -br addr show dev "${IFACE}"
  exit 0
else
  echo "Invalid --mode '${MODE}' (expected 'auto', 'dual-ip', 'dedicated', or 'restore-dhcp')" >&2
  exit 1
fi

echo ""
echo "Active addresses on ${IFACE}:"
ip -4 -br addr show dev "${IFACE}"
echo "Default IPv4 routes (lowest metric wins):"
ip -4 route show default
echo ""
for TARGET in "${ROBOT_IP}" "${ORIN_IP}"; do
  if ping -c 1 -W 1 -I "${HOST_IP}" "${TARGET}" >/dev/null 2>&1; then
    echo "REACHABLE: ${TARGET} (from ${HOST_IP} on ${IFACE})"
  else
    echo "NOT YET REACHABLE: ${TARGET} (check G1 power & Ethernet cable on ${IFACE} / switch)"
  fi
done
