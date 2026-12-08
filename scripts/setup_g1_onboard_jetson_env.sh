#!/usr/bin/env bash
# Onboard Jetson (aarch64 / JetPack 6, CUDA 12.6 + TensorRT 10.3.0) setup for g1_teleop.
# Keeps the isolated Python 3.10 venv free of system numpy/scipy while linking system TensorRT 10.3 bindings and
# Unitree SDK2/CycloneDDS, then verifies native TensorRT + SDK CRC parity (never touches motors).
set -euo pipefail

if [ "$(uname -m)" != "aarch64" ]; then
  echo "This script targets Jetson aarch64 onboard hosts; on x86_64 use scripts/setup_g1_robot_gpu_env.sh." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT/.venv}"
UV="${UV:-$HOME/.local/bin/uv}"
MIRROR="${MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
SDK_DIR="${SDK_DIR:-/home/unitree/g1_deploy_supermimic/unitree_sdk2_python}"
SYS_DIST="${SYS_DIST:-/usr/lib/python3.10/dist-packages}"
CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-/home/unitree/cyclonedds/install}"

[ -x "$ENV_DIR/bin/python" ] || "$UV" venv --python 3.10 "$ENV_DIR"
"$UV" pip install --python "$ENV_DIR/bin/python" --index-url "$MIRROR" \
  numpy==1.26.4 scipy==1.15.3 onnxruntime==1.23.2 cyclonedds==0.10.2 mujoco==3.3.7 pytest

if [ -d "$SDK_DIR" ]; then
  "$UV" pip install --python "$ENV_DIR/bin/python" --no-deps -e "$SDK_DIR"
else
  echo "WARNING: unitree_sdk2_python not found at $SDK_DIR; install manually before DDS tests." >&2
fi

SITE_PKGS="$("$ENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
for item in "$SYS_DIST"/tensorrt*; do
  [ -e "$item" ] || continue
  ln -sfn "$item" "$SITE_PKGS/$(basename "$item")"
done

cd "$ROOT"
CYCLONEDDS_HOME="$CYCLONEDDS_HOME" LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:${LD_LIBRARY_PATH:-}" \
OPENBLAS_NUM_THREADS=1 "$ENV_DIR/bin/python" - <<'EOF'
from g1_teleop.wbc_deploy.policies.gpu_runtime import probe_gpu_runtime
print(probe_gpu_runtime())
EOF
