#!/usr/bin/env bash
# GPU variant of the robot-side runtime (process 2) for SONIC on CUDA / TensorRT (2026-11-16).
# Creates outputs/g1_robot/runtime_gpu (Python 3.10) next to the untouched CPU runtime outputs/g1_robot/runtime:
# same pinned packages, except onnxruntime -> onnxruntime-gpu 1.22.0 plus the CUDA 12.9 / cuDNN 9.10 runtime wheels
# at the exact versions of the vision runtime (g1_teleop/envs/vision_base.lock.txt). TensorRT 10.9 is NOT installed
# here: the python-independent libraries of asset trt10_libs (outputs/g1_teleop/envs/trt10/tensorrt_libs, built by
# g1_teleop/envs/setup_vision_trt.sh) are dlopened at run time by g1_teleop/wbc_deploy/policies/gpu_runtime.py.
# Requires outputs/g1_robot/src/unitree_sdk2_python (scripts/setup_g1_robot_env.sh). Output: g1_teleop/envs/robot_gpu.lock.txt
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="$ROOT/outputs/g1_robot"
ENV="$BASE/runtime_gpu"
UV="${UV:-$HOME/.local/bin/uv}"
MIRROR="${MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"

[ -d "$BASE/src/unitree_sdk2_python" ] || { echo "run scripts/setup_g1_robot_env.sh first" >&2; exit 2; }
[ -x "$ENV/bin/python" ] || "$UV" venv --python 3.10 "$ENV"
"$UV" pip install --python "$ENV/bin/python" --index-url "$MIRROR" \
  numpy==1.26.4 scipy==1.14.1 mujoco==3.3.7 cyclonedds==0.10.2 pytest \
  onnxruntime-gpu==1.22.0 \
  nvidia-cublas-cu12==12.9.2.10 nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79 \
  nvidia-cudnn-cu12==9.10.2.21 nvidia-cufft-cu12==11.4.1.4 nvidia-curand-cu12==10.3.10.19 \
  nvidia-nvjitlink-cu12==12.9.86
# Same editable SDK checkout as the CPU runtime (its setup.py omits the crc_*.so package data).
"$UV" pip install --python "$ENV/bin/python" --no-deps -e "$BASE/src/unitree_sdk2_python"
{
  echo "# outputs/g1_robot/runtime_gpu, built by scripts/setup_g1_robot_gpu_env.sh (uv pip freeze)."
  "$UV" pip freeze --python "$ENV/bin/python" | sed "s#file://$ROOT/#./#"
} > "$ROOT/g1_teleop/envs/robot_gpu.lock.txt"

cd "$ROOT"
OPENBLAS_NUM_THREADS=1 "$ENV/bin/python" - <<'EOF'
import sys
sys.path.insert(0, ".")
import onnxruntime as ort
from unitree_sdk2py.utils.crc import CRC  # noqa: F401  (SDK + crc .so importable)
from g1_teleop.wbc_deploy.policies.gpu_runtime import probe_gpu_runtime
print("ort", ort.__version__, ort.get_available_providers())
print(probe_gpu_runtime())
EOF
