#!/usr/bin/env bash
# Robot-side runtime for process 2 (python -m g1_teleop.tools.run_robot, python -m g1_teleop.tools.robot_probe).
# Separate from the fixed vision runtime outputs/local_cpu/runtime (Python 3.11), because cyclonedds 0.10.2 - the
# version unitree_sdk2_python pins - ships manylinux wheels only up to CPython 3.10.
# Creates outputs/g1_robot/runtime (Python 3.10) and outputs/g1_robot/src/{unitree_sdk2_python,unitree_mujoco} at
# pinned commits, then checks that the SDK's LowCmd CRC equals g1_teleop's implementation and Twist2Policy loads.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="$ROOT/outputs/g1_robot"
SDK_COMMIT=814556d15970dd2ecf1c9984e845ca02ab07e206
SIM_COMMIT=1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
mkdir -p "$BASE/src"
cd "$BASE/src"
[ -d unitree_sdk2_python ] || git clone https://github.com/unitreerobotics/unitree_sdk2_python
git -C unitree_sdk2_python checkout -q "$SDK_COMMIT"
[ -d unitree_mujoco ] || git clone https://github.com/unitreerobotics/unitree_mujoco
git -C unitree_mujoco fetch -q --depth 1 origin "$SIM_COMMIT" 2>/dev/null || true
git -C unitree_mujoco checkout -q "$SIM_COMMIT"

cd "$BASE"
[ -x runtime/bin/python ] || uv venv --python 3.10 runtime
uv pip install --python runtime/bin/python \
  numpy==1.26.4 scipy==1.14.1 onnxruntime==1.22.0 mujoco==3.3.7 cyclonedds==0.10.2 pytest
# Editable install is required because unitree_sdk2_python's setup.py omits package_data for utils/lib/crc_*.so.
uv pip install --python runtime/bin/python --no-deps -e ./src/unitree_sdk2_python

cd "$ROOT"
OPENBLAS_NUM_THREADS=1 "$BASE/runtime/bin/python" - <<'EOF'
import sys
import numpy as np
sys.path.insert(0, ".")
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC
from g1_teleop.wbc_deploy.lowcmd import hg_lowcmd_crc, N_MOTOR_IDL
from g1_teleop.wbc_deploy.policies import load_policy
rng = np.random.default_rng(1)
for trial in range(20):
    c = unitree_hg_msg_dds__LowCmd_()
    c.mode_pr, c.mode_machine = 0, int(rng.integers(0, 255))
    vals = {k: rng.normal(size=N_MOTOR_IDL).astype(np.float32) for k in ("q", "dq", "tau", "kp", "kd")}
    modes = rng.integers(0, 2, N_MOTOR_IDL)
    for i in range(N_MOTOR_IDL):
        m = c.motor_cmd[i]
        m.mode = int(modes[i])
        for k, v in vals.items():
            setattr(m, k, float(v[i]))
    sdk = CRC().Crc(c)
    ours = hg_lowcmd_crc(mode_pr=0, mode_machine=c.mode_machine, motor_mode=modes, **vals)
    assert sdk == ours, (trial, hex(sdk), hex(ours))
load_policy("twist2", sim=False)
print("OK: SDK CRC == g1_teleop lowcmd CRC on 20 random LowCmd_; Twist2Policy loads in the robot-side runtime")
EOF
