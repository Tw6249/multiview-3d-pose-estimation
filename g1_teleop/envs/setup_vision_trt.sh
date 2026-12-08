#!/usr/bin/env bash
# Build outputs/g1_teleop/envs/vision_trt: the fixed vision runtime's exact package set (vision_base.lock.txt) plus
# TensorRT 10.9 (CUDA 12 build) for the 3B perception backend (重构方案 §3.2). RTX 5090 = Blackwell sm_120 needs
# TensorRT >= 10.8; 10.9.0.34 is the version onnxruntime-gpu 1.22's TensorRT EP targets.
# The original runtime outputs/local_cpu/runtime is not touched. Output: vision_trt.lock.txt (full freeze).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV="$ROOT/outputs/g1_teleop/envs/vision_trt"
UV="${UV:-$HOME/.local/bin/uv}"
MIRROR="${MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
NVIDIA_INDEX="${NVIDIA_INDEX:-https://pypi.nvidia.com}"
TRT_VERSION="${TRT_VERSION:-10.9.0.34}"

if [[ ! -x "$ENV/bin/python" ]]; then
  "$UV" venv --python 3.11.9 "$ENV"
fi
grep -v '^#' "$ROOT/g1_teleop/envs/vision_base.lock.txt" > "$ENV/base_requirements.txt"
"$UV" pip install --python "$ENV/bin/python" --index-url "$MIRROR" -r "$ENV/base_requirements.txt"
# TensorRT wheels come from NVIDIA's index (the PyPI mirror only carries sdists that download them at build time).
# --no-deps: the CUDA 12.9 runtime / cuDNN 9.10 / cuBLAS of the base set are kept exactly.
"$UV" pip install --python "$ENV/bin/python" --index-url "$NVIDIA_INDEX" --no-deps \
  "tensorrt-cu12-libs==$TRT_VERSION" "tensorrt-cu12-bindings==$TRT_VERSION" "tensorrt-cu12==$TRT_VERSION"
{
  echo "# outputs/g1_teleop/envs/vision_trt, built by g1_teleop/envs/setup_vision_trt.sh (uv pip freeze)."
  "$UV" pip freeze --python "$ENV/bin/python"
} > "$ROOT/g1_teleop/envs/vision_trt.lock.txt"
"$ENV/bin/python" -c "import tensorrt as trt, onnxruntime as ort; print('tensorrt', trt.__version__); print('ort', ort.__version__, ort.get_available_providers())"
