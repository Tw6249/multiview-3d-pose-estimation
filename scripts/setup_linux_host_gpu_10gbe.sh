#!/usr/bin/env bash
# Idempotent Linux workstation setup for:
#   1. NVIDIA RTX 5090 (PCI 10de:2b85) open kernel driver (nvidia-driver-595-open)
#   2. Intel X550T 10GbE NIC (enp130s0f1) Jumbo Frames (MTU 9000), RX ring buffer (4096),
#      and 64 MB UDP socket receive buffers for 4-6 Hikrobot MV-CS020-10GC cameras @ 50 Hz
#   3. Optional Realtek RTL8125 2.5GbE NIC (enp131s0) dedicated subnet (192.168.123.99/24) for Unitree G1 EDU DDS
set -euo pipefail

CAM_IFACE="${CAM_IFACE:-enp130s0f1}"
ROBOT_IFACE="${ROBOT_IFACE:-enp131s0}"
INSTALL_NVIDIA_DRIVER="${INSTALL_NVIDIA_DRIVER:-1}"
CONFIGURE_ROBOT_NIC="${CONFIGURE_ROBOT_NIC:-0}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run as root: sudo bash scripts/setup_linux_host_gpu_10gbe.sh" >&2
  exit 1
fi

echo "[1/3] Tuning Linux kernel UDP & network backlog buffers for 10GbE GigE Vision..."
cat >/etc/sysctl.d/99-z-g1-10gbe-gige-vision.conf <<'EOF'
net.core.rmem_max = 67108864
net.core.rmem_default = 33554432
net.core.wmem_max = 33554432
net.core.netdev_max_backlog = 30000
net.ipv4.conf.all.rp_filter = 0
net.ipv4.conf.default.rp_filter = 0
EOF
sed -i 's/^net\.core\.rmem_max.*/net.core.rmem_max = 67108864/' /etc/sysctl.conf 2>/dev/null || true
sysctl -p /etc/sysctl.d/99-z-g1-10gbe-gige-vision.conf >/dev/null

echo "[2/3] Configuring 10GbE camera interface (${CAM_IFACE}): MTU 9000 + RX ring..."
if ip link show "${CAM_IFACE}" >/dev/null 2>&1; then
  ip link set dev "${CAM_IFACE}" mtu 9000 up || true
  if command -v ethtool >/dev/null 2>&1; then
    ethtool -G "${CAM_IFACE}" rx 4096 tx 4096 2>/dev/null || true
    ethtool -C "${CAM_IFACE}" rx-usecs 10 2>/dev/null || true
  fi
  echo "  ${CAM_IFACE}: $(cat /sys/class/net/${CAM_IFACE}/mtu) B MTU, speed $(cat /sys/class/net/${CAM_IFACE}/speed 2>/dev/null || echo unknown) Mb/s"
else
  echo "  Warning: interface ${CAM_IFACE} not found"
fi

if [[ "${CONFIGURE_ROBOT_NIC}" == "1" ]] && ip link show "${ROBOT_IFACE}" >/dev/null 2>&1; then
  echo "  Configuring robot DDS interface (${ROBOT_IFACE}) -> 192.168.123.99/24..."
  ip link set dev "${ROBOT_IFACE}" up
  ip addr replace 192.168.123.99/24 dev "${ROBOT_IFACE}"
fi

if [[ "${INSTALL_NVIDIA_DRIVER}" == "1" ]]; then
  if [[ -e /dev/nvidiactl ]] && command -v nvidia-smi >/dev/null 2>&1; then
    echo "[3/3] NVIDIA kernel driver is already active:"
    nvidia-smi -L
  else
    if ! dpkg -s nvidia-driver-595-open >/dev/null 2>&1; then
      echo "[3/3] Installing recommended NVIDIA open kernel driver (nvidia-driver-595-open) for RTX 5090..."
      apt-get update
      DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-driver-595-open
    fi
    echo "[3/3] Unloading nouveau (refcount=0) and hot-loading NVIDIA kernel modules for RTX 5090..."
    if lsmod | grep -q "^nouveau "; then
      echo 0 > /sys/class/vtconsole/vtcon1/bind 2>/dev/null || true
      modprobe -r nouveau 2>/dev/null || rmmod nouveau 2>/dev/null || true
    fi
    modprobe nvidia && modprobe nvidia_uvm && modprobe nvidia_modeset && modprobe nvidia_drm || true
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L; then
      echo "RTX 5090 is now online without reboot!"
    else
      echo "nouveau is still held by display server; please run: sudo reboot"
    fi
  fi
fi
