"""Roban S17 (Leju Roban 2.2, 21 body DoF) reference packing and HEFT wire-order mapping.

Contract
--------
Inputs:
  `RobotReference` with `n_joints == 21` in Roban S17 SDK joint order (`configs/robot_roban_s17_21dof.json`).
Outputs:
  - Shared-memory seqlock flat float64 vector (`ROBAN_REFERENCE_PACKED_SIZE = 61`,
    `ROBAN_REFERENCE_LAYOUT_VERSION = 2001`) via `pack_roban_reference` / `unpack_roban_reference`.
  - HEFT policy / CycloneDDS `leju::msgs::HeftReference` 21-DoF joint vector `(q_heft, qd_heft)` via
    `roban_reference_to_heft_q_qd` and inverse `heft_q_to_roban_sdk`.
Units & Coordinate Frames:
  Metres, radians, rad/s, seconds; world frame W (+X forward, +Y left, +Z up); root quaternion [w, x, y, z].
  HEFT joint order (`waist_yaw_joint, leg_l1..l6, leg_r1..r6, zarm_l1..l4, zarm_r1..l4`) applies
  `waist_yaw_joint` sign `-1.0` relative to `biped_s17.xml` / SDK order, matching upstream
  `Leek-LYK/lejulab_platform` (`leju_gmr_common/app.py:514`, `heft_rl_controller.cpp:568-595`,
  `retargeting/heft_csv.py`).
Failure Behavior:
  Non-21-DoF arrays, non-finite values, zero-norm quaternions, or unknown status/source codes raise `ValueError`.
Verification:
  `g1_teleop/tests/test_roban_heft_bridge.py`.
"""
from __future__ import annotations

import functools
import numpy as np

from .messages import (
    REFERENCE_SOURCE_CODES,
    REFERENCE_SOURCE_NAMES,
    REFERENCE_STATUS_CODES,
    REFERENCE_STATUS_NAMES,
    RobotReference,
)
from .robot_spec import JointIndexMap, RobotSpec, load_robot_spec

N_ROBAN_JOINTS = 21
ROBAN_REFERENCE_LAYOUT_VERSION = 2001

_ROBAN_REF_FIELDS = (
    ("layout_version", 1),
    ("seq", 1),
    ("t_capture_s", 1),
    ("t_host_publish_s", 1),
    ("status", 1),
    ("source", 1),
    ("root_pos_m", 3),
    ("root_quat_wxyz", 4),
    ("joint_pos_rad", N_ROBAN_JOINTS),
    ("root_lin_vel_m_s", 3),
    ("root_ang_vel_rad_s", 3),
    ("joint_vel_rad_s", N_ROBAN_JOINTS),
)
ROBAN_REFERENCE_PACKED_SLICES: dict[str, slice] = {}
_off = 0
for _name, _n in _ROBAN_REF_FIELDS:
    ROBAN_REFERENCE_PACKED_SLICES[_name] = slice(_off, _off + _n)
    _off += _n
ROBAN_REFERENCE_PACKED_SIZE = _off  # 61 float64

# Verified against Leek-LYK/lejulab_platform@3d904079:
#   - src/leju_gmr_common/leju_gmr_common/app.py:514  (heft_q[0] = -heft_q[0])
#   - src/leju-controllers/leju-rl-controller/config/17/controllers/config_heft.yaml (joint_direction[0] = -1.0)
#   - g1_teleop/retargeting/heft_csv.py (_HEFT_JOINT_DIRECTION)
HEFT_JOINT_DIRECTION = np.array([-1.0] + [1.0] * (N_ROBAN_JOINTS - 1), dtype=np.float64)


@functools.lru_cache(maxsize=1)
def _default_roban_heft_map() -> tuple[RobotSpec, JointIndexMap]:
    spec = load_robot_spec("robot_roban_s17_21dof")
    heft_names = spec.subsets["heft_policy_21dof"]
    return spec, JointIndexMap(spec.joint_names, heft_names)


def roban_heft_joint_map(spec: RobotSpec | None = None) -> tuple[RobotSpec, JointIndexMap]:
    """Return `(RobotSpec, JointIndexMap(sdk -> heft))` for Roban S17 21-DoF."""
    if spec is None:
        return _default_roban_heft_map()
    return spec, JointIndexMap(spec.joint_names, spec.subsets["heft_policy_21dof"])


def pack_roban_reference(ref: RobotReference) -> np.ndarray:
    """Pack a 21-DoF Roban S17 `RobotReference` into a flat `(61,)` float64 array."""
    ref.validate(n_joints=N_ROBAN_JOINTS)
    out = np.empty(ROBAN_REFERENCE_PACKED_SIZE, dtype=np.float64)
    s = ROBAN_REFERENCE_PACKED_SLICES
    out[s["layout_version"]] = ROBAN_REFERENCE_LAYOUT_VERSION
    out[s["seq"]] = float(ref.seq)
    out[s["t_capture_s"]] = float(ref.t_capture_s)
    out[s["t_host_publish_s"]] = float(ref.t_host_publish_s)
    out[s["status"]] = REFERENCE_STATUS_CODES[ref.status]
    out[s["source"]] = REFERENCE_SOURCE_CODES[ref.source]
    for name in (
        "root_pos_m",
        "root_quat_wxyz",
        "joint_pos_rad",
        "root_lin_vel_m_s",
        "root_ang_vel_rad_s",
        "joint_vel_rad_s",
    ):
        out[s[name]] = np.asarray(getattr(ref, name), dtype=np.float64)
    return out


def unpack_roban_reference(buf: np.ndarray) -> RobotReference:
    """Unpack a `(61,)` float64 buffer into a 21-DoF Roban S17 `RobotReference`."""
    a = np.asarray(buf, dtype=np.float64)
    if a.shape != (ROBAN_REFERENCE_PACKED_SIZE,):
        raise ValueError(f"packed roban_s17 reference must have shape ({ROBAN_REFERENCE_PACKED_SIZE},), got {a.shape}")
    s = ROBAN_REFERENCE_PACKED_SLICES
    version = int(a[s["layout_version"]][0])
    if version != ROBAN_REFERENCE_LAYOUT_VERSION:
        raise ValueError(f"roban_s17 reference layout version {version} != {ROBAN_REFERENCE_LAYOUT_VERSION}")
    status_code = int(a[s["status"]][0])
    source_code = int(a[s["source"]][0])
    if status_code not in REFERENCE_STATUS_NAMES or source_code not in REFERENCE_SOURCE_NAMES:
        raise ValueError("packed roban_s17 reference has an unknown status or source code")
    return RobotReference(
        seq=int(a[s["seq"]][0]),
        t_capture_s=float(a[s["t_capture_s"]][0]),
        t_host_publish_s=float(a[s["t_host_publish_s"]][0]),
        root_pos_m=a[s["root_pos_m"]].copy(),
        root_quat_wxyz=a[s["root_quat_wxyz"]].copy(),
        joint_pos_rad=a[s["joint_pos_rad"]].copy(),
        root_lin_vel_m_s=a[s["root_lin_vel_m_s"]].copy(),
        root_ang_vel_rad_s=a[s["root_ang_vel_rad_s"]].copy(),
        joint_vel_rad_s=a[s["joint_vel_rad_s"]].copy(),
        status=REFERENCE_STATUS_NAMES[status_code],
        source=REFERENCE_SOURCE_NAMES[source_code],
    )


def roban_reference_to_heft_q_qd(
    ref: RobotReference,
    *,
    spec: RobotSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 21-DoF Roban SDK-order `(joint_pos_rad, joint_vel_rad_s)` to HEFT wire order & sign."""
    ref.validate(n_joints=N_ROBAN_JOINTS)
    _, jmap = roban_heft_joint_map(spec)
    q_heft = jmap.to_dst(np.asarray(ref.joint_pos_rad, dtype=np.float64)) * HEFT_JOINT_DIRECTION
    qd_heft = jmap.to_dst(np.asarray(ref.joint_vel_rad_s, dtype=np.float64)) * HEFT_JOINT_DIRECTION
    return q_heft, qd_heft


def heft_q_to_roban_sdk(q_heft: np.ndarray, *, spec: RobotSpec | None = None) -> np.ndarray:
    """Inverse of `roban_reference_to_heft_q_qd`: HEFT wire order & sign -> 21-DoF Roban SDK order."""
    arr = np.asarray(q_heft, dtype=np.float64)
    if arr.shape != (N_ROBAN_JOINTS,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"q_heft must be finite ({N_ROBAN_JOINTS},), got {arr.shape}")
    _, jmap = roban_heft_joint_map(spec)
    return jmap.to_src(arr * HEFT_JOINT_DIRECTION)


__all__ = [
    "HEFT_JOINT_DIRECTION",
    "N_ROBAN_JOINTS",
    "ROBAN_REFERENCE_LAYOUT_VERSION",
    "ROBAN_REFERENCE_PACKED_SIZE",
    "ROBAN_REFERENCE_PACKED_SLICES",
    "heft_q_to_roban_sdk",
    "pack_roban_reference",
    "roban_heft_joint_map",
    "roban_reference_to_heft_q_qd",
    "unpack_roban_reference",
]
