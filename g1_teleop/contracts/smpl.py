"""SMPL-24 message contract for the optional Route-2 SMPL -> SONIC Mode 2 branch.

Units:   metres (m), radians (rad), seconds (s).
Frames:  World W (+X forward, +Y left, +Z up, floor z = 0).
         `root_quat_wxyz` [w, x, y, z] is the SMPL pelvis orientation in W where identity [1, 0, 0, 0] is upright
         facing +X (+Y left, +Z up), matching SONIC's `remove_smpl_base_rot(smpl_root_ytoz_up(q_yup))` convention.
         `joints_local_m` (24, 3) are the 24 canonical SMPL body joints expressed in each frame's own root-local Z-up
         frame: `R_root_W^T @ (joints_world_m - joints_world_m[0])`, so `joints_local_m[0] == [0, 0, 0]`.
         `wrist_q6_rad` (6,) are the 6 G1 wrist joint positions in SONIC IsaacLab order:
         (left_wrist_roll, right_wrist_roll, left_wrist_pitch, right_wrist_pitch, left_wrist_yaw, right_wrist_yaw).
Time:    `t_capture_s` camera PTP seconds; `t_host_publish_s` host CLOCK_MONOTONIC seconds (NaN before publication).
Failure: `validate()` raises ValueError on wrong shape, non-finite values, non-unit quaternion, or unknown status.
         Zero external dependencies beyond numpy (Python 3.10+ compatible for g1_robot runtime isolation).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .messages import (REFERENCE_SOURCE_CODES, REFERENCE_SOURCE_NAMES, REFERENCE_STATUS_CODES,
                       REFERENCE_STATUS_NAMES, _arr, _finite, _is_unit_quat)

N_SMPL_JOINTS = 24
N_SMPL_WRISTS = 6

# Canonical SMPL-24 joint order expected by GEAR-SONIC Mode 2 (`smpl_joints_*`).
SMPL_24_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
)
SMPL_IDX: dict[str, int] = {name: i for i, name in enumerate(SMPL_24_NAMES)}

# Parent index in SMPL-24 (-1 = root). Topologically sorted (parent[j] < j).
SMPL_24_PARENTS: tuple[int, ...] = (
    -1,  # 0  pelvis
    0,   # 1  left_hip
    0,   # 2  right_hip
    0,   # 3  spine1
    1,   # 4  left_knee
    2,   # 5  right_knee
    3,   # 6  spine2
    4,   # 7  left_ankle
    5,   # 8  right_ankle
    6,   # 9  spine3
    7,   # 10 left_foot
    8,   # 11 right_foot
    9,   # 12 neck
    9,   # 13 left_collar
    9,   # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
    20,  # 22 left_hand
    21,  # 23 right_hand
)

# Indices into SMPL-X 55-joint array that produce canonical SMPL-24:
#   0..21 = SMPL-X body joints (pelvis .. right_wrist)
#   28    = SMPL-X left_middle1  -> SMPL left_hand (parent = left_wrist 20)
#   43    = SMPL-X right_middle1 -> SMPL right_hand (parent = right_wrist 21)
SMPLX_TO_SMPL24_INDICES: tuple[int, ...] = tuple(range(22)) + (28, 43)

# Left/right mirror permutation of SMPL-24 indices.
SMPL_24_MIRROR_PERMUTATION: tuple[int, ...] = (
    0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22,
)

# SONIC IsaacLab wrist joint order for `motion_joint_positions_wrists_*`.
SONIC_WRIST_JOINT_NAMES: tuple[str, ...] = (
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)


@dataclass
class SmplReference:
    """One SMPL-24 pose reference frame for GEAR-SONIC Mode 2 (`encoder_mode='smpl'`).

    seq:              monotonically increasing frame/tick index.
    t_capture_s:      camera PTP capture timestamp (s), finite.
    t_host_publish_s: host CLOCK_MONOTONIC timestamp (s), NaN if unpublished.
    root_pos_m:       (3,) float64 SMPL pelvis position in world W (m). Not read by SONIC; used for evaluation.
    root_quat_wxyz:   (4,) float64 unit quaternion [w, x, y, z] in W (identity = upright facing +X).
    joints_local_m:   (24, 3) float64 canonical SMPL-24 joint positions in per-frame root-local Z-up frame (m).
    wrist_q6_rad:     (6,) float64 G1 wrist joint positions in SONIC_WRIST_JOINT_NAMES order (rad).
    status:           one of REFERENCE_STATUS_CODES keys ('calibrating', 'tracking', 'no_valid_reference', ...).
    source:           origin identifier ('smpl_ik', 'synthetic', 'replay', 'stance').
    """
    seq: int
    t_capture_s: float
    t_host_publish_s: float
    root_pos_m: np.ndarray
    root_quat_wxyz: np.ndarray
    joints_local_m: np.ndarray
    wrist_q6_rad: np.ndarray
    status: str = "tracking"
    source: str = "smpl_ik"

    def validate(self) -> None:
        if not math.isfinite(float(self.t_capture_s)):
            raise ValueError("t_capture_s must be finite")
        if self.status not in REFERENCE_STATUS_CODES:
            raise ValueError(f"unknown status {self.status!r}")
        rp = _arr(self.root_pos_m, (3,), "root_pos_m")
        rq = _arr(self.root_quat_wxyz, (4,), "root_quat_wxyz")
        jl = _arr(self.joints_local_m, (N_SMPL_JOINTS, 3), "joints_local_m")
        wq = _arr(self.wrist_q6_rad, (N_SMPL_WRISTS,), "wrist_q6_rad")
        _finite(rp, "root_pos_m")
        _finite(jl, "joints_local_m")
        _finite(wq, "wrist_q6_rad")
        if not _is_unit_quat(rq, tol=1e-4):
            raise ValueError(f"root_quat_wxyz must be a unit quaternion, norm={float(np.linalg.norm(rq)):.6f}")
        if float(np.linalg.norm(jl[0])) > 1e-4:
            raise ValueError(f"joints_local_m[0] (pelvis) must be at origin, got {jl[0]}")

    def joints_world_m(self) -> np.ndarray:
        """Reconstruct world-frame (24, 3) SMPL joint positions in W (m)."""
        w, x, y, z = (float(v) for v in self.root_quat_wxyz)
        n = math.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / n, x / n, y / n, z / n
        R = np.array([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)
        return self.root_pos_m[None, :] + self.joints_local_m @ R.T


def mirror_smpl_joints_local(joints_local_m: np.ndarray) -> np.ndarray:
    """Mirror (..., 24, 3) root-local SMPL joints across XZ plane (y -> -y) and swap left/right."""
    j = np.asarray(joints_local_m, dtype=np.float64)
    if j.shape[-2:] != (N_SMPL_JOINTS, 3):
        raise ValueError(f"expected (..., 24, 3), got {j.shape}")
    out = j[..., list(SMPL_24_MIRROR_PERMUTATION), :].copy()
    out[..., 1] *= -1.0
    return out


# ---- flat layouts (bus payload, controller vector) ------------------------------------------------------------------
# Bus payload of one SmplReference (shared-memory bus, NEW 2026-11-20). The layout version is deliberately far from
# REFERENCE_LAYOUT_VERSION (1): a RobotReference subscriber attached to an SMPL segment (or the reverse) fails with
# BusLayoutError instead of decoding the other message. Bump on any change.
SMPL_REFERENCE_LAYOUT_VERSION = 1001
_SMPL_FIELDS = (("layout_version", 1), ("seq", 1), ("t_capture_s", 1), ("t_host_publish_s", 1), ("status", 1),
                ("source", 1), ("root_pos_m", 3), ("root_quat_wxyz", 4), ("joints_local_m", 3 * N_SMPL_JOINTS),
                ("wrist_q6_rad", N_SMPL_WRISTS))
SMPL_PACKED_SLICES: dict[str, slice] = {}
_o = 0
for _name, _n in _SMPL_FIELDS:
    SMPL_PACKED_SLICES[_name] = slice(_o, _o + _n)
    _o += _n
SMPL_PACKED_SIZE = _o   # 91 float64


def pack_smpl_reference(ref: SmplReference) -> np.ndarray:
    """Flat float64 payload (SMPL_PACKED_SIZE,) of a SmplReference. KeyError for an unknown status / source."""
    out = np.empty(SMPL_PACKED_SIZE, dtype=np.float64)
    s = SMPL_PACKED_SLICES
    out[s["layout_version"]] = SMPL_REFERENCE_LAYOUT_VERSION
    out[s["seq"]] = float(ref.seq)
    out[s["t_capture_s"]] = float(ref.t_capture_s)
    out[s["t_host_publish_s"]] = float(ref.t_host_publish_s)
    out[s["status"]] = REFERENCE_STATUS_CODES[ref.status]
    out[s["source"]] = REFERENCE_SOURCE_CODES[ref.source]
    out[s["root_pos_m"]] = np.asarray(ref.root_pos_m, dtype=np.float64)
    out[s["root_quat_wxyz"]] = np.asarray(ref.root_quat_wxyz, dtype=np.float64)
    out[s["joints_local_m"]] = np.asarray(ref.joints_local_m, dtype=np.float64).reshape(-1)
    out[s["wrist_q6_rad"]] = np.asarray(ref.wrist_q6_rad, dtype=np.float64)
    return out


def unpack_smpl_reference(buf: np.ndarray) -> SmplReference:
    """Inverse of pack_smpl_reference. ValueError on a wrong size, layout version or unknown status / source code."""
    a = _arr(buf, (SMPL_PACKED_SIZE,), "packed SMPL reference")
    s = SMPL_PACKED_SLICES
    version = int(a[s["layout_version"]][0])
    if version != SMPL_REFERENCE_LAYOUT_VERSION:
        raise ValueError(f"SMPL reference layout version {version} != {SMPL_REFERENCE_LAYOUT_VERSION}")
    status_code = int(a[s["status"]][0])
    source_code = int(a[s["source"]][0])
    if status_code not in REFERENCE_STATUS_NAMES or source_code not in REFERENCE_SOURCE_NAMES:
        raise ValueError("packed SMPL reference has an unknown status or source code")
    return SmplReference(
        seq=int(a[s["seq"]][0]), t_capture_s=float(a[s["t_capture_s"]][0]),
        t_host_publish_s=float(a[s["t_host_publish_s"]][0]),
        root_pos_m=a[s["root_pos_m"]].copy(), root_quat_wxyz=a[s["root_quat_wxyz"]].copy(),
        joints_local_m=a[s["joints_local_m"]].reshape(N_SMPL_JOINTS, 3).copy(),
        wrist_q6_rad=a[s["wrist_q6_rad"]].copy(),
        status=REFERENCE_STATUS_NAMES[status_code], source=REFERENCE_SOURCE_NAMES[source_code])


# Controller vector of an SmplReference, same leading layout as the legacy q36 of a RobotReference so the controller's
# reference path (wbc_deploy/reference_guard.py: conditioning, loss fallback, blends, yaw alignment) runs unchanged:
#   q (7 + SMPL_VECTOR_N_BODY,) = [root xyz (m, W), root quaternion [w, x, y, z] (W),
#                                  joints_local_m[1:] (23 x 3 m, root-local, row-major), wrist_q6_rad (6 rad)]
# The pelvis row of joints_local_m (always 0) is left out, so every blend keeps it exactly at the origin.
SMPL_VECTOR_N_BODY = 3 * (N_SMPL_JOINTS - 1) + N_SMPL_WRISTS   # 75
SMPL_VECTOR_SIZE = 7 + SMPL_VECTOR_N_BODY                       # 82


def smpl_reference_to_vector(ref: SmplReference) -> np.ndarray:
    """(SMPL_VECTOR_SIZE,) controller vector of `ref` (see above). ValueError on wrong shapes."""
    out = np.empty(SMPL_VECTOR_SIZE, dtype=np.float64)
    out[0:3] = _arr(ref.root_pos_m, (3,), "root_pos_m")
    out[3:7] = _arr(ref.root_quat_wxyz, (4,), "root_quat_wxyz")
    out[7:7 + 3 * (N_SMPL_JOINTS - 1)] = _arr(ref.joints_local_m, (N_SMPL_JOINTS, 3), "joints_local_m")[1:].reshape(-1)
    out[7 + 3 * (N_SMPL_JOINTS - 1):] = _arr(ref.wrist_q6_rad, (N_SMPL_WRISTS,), "wrist_q6_rad")
    return out


def smpl_vector_body(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(joints_local_m (24, 3) with the pelvis row at the origin, wrist_q6_rad (6,)) of a controller vector body
    q[7:] (SMPL_VECTOR_N_BODY,)."""
    body = np.asarray(q, dtype=np.float64)
    if body.shape != (SMPL_VECTOR_N_BODY,):
        raise ValueError(f"SMPL vector body must have shape ({SMPL_VECTOR_N_BODY},), got {body.shape}")
    joints = np.zeros((N_SMPL_JOINTS, 3), dtype=np.float64)
    joints[1:] = body[:3 * (N_SMPL_JOINTS - 1)].reshape(N_SMPL_JOINTS - 1, 3)
    return joints, body[3 * (N_SMPL_JOINTS - 1):].copy()


def smpl_reference_from_vector(q: np.ndarray, *, seq: int, t_capture_s: float, t_host_publish_s: float,
                               status: str, source: str) -> SmplReference:
    """SmplReference of a controller vector (root quaternion normalised). ValueError on a wrong shape or a zero
    quaternion."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (SMPL_VECTOR_SIZE,):
        raise ValueError(f"SMPL vector must have shape ({SMPL_VECTOR_SIZE},), got {q.shape}")
    n = float(np.linalg.norm(q[3:7]))
    if not (math.isfinite(n) and n > 1e-9):
        raise ValueError("SMPL vector root quaternion has zero norm")
    joints, wrists = smpl_vector_body(q[7:])
    return SmplReference(seq=int(seq), t_capture_s=float(t_capture_s), t_host_publish_s=float(t_host_publish_s),
                         root_pos_m=q[0:3].copy(), root_quat_wxyz=q[3:7] / n, joints_local_m=joints,
                         wrist_q6_rad=wrists, status=status, source=source)
