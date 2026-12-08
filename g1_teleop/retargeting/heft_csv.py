"""LejuLab HEFT 49-column deploy CSV import/export for Roban S17 (21 body DoF).

Ported from g1_imitation/core/s45c_keypoint_ik.py (export_heft_deploy_csv, load_heft_deploy_csv; git 97c45ce)
and aligned with Leek-LYK/lejulab_platform@3d904079 config/17/controllers/config_heft.yaml.

Layout (tab-separated, 49 columns):
  0..2   body_pos_{x,y,z} (m, world W)
  3..6   body_quat_{w,x,y,z} (W)
  7..27  joint_pos00..20 (rad, HEFT order with waist_yaw_joint sign -1)
  28..48 joint_vel_00..20 (rad/s, HEFT order with waist_yaw_joint sign -1)

Units: m, rad, rad/s, s. Failure: raises ValueError on wrong shapes or non-finite values.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..contracts.messages import RobotReference
from ..contracts.robot_spec import JointIndexMap, RobotSpec, load_robot_spec

_HEFT_JOINT_DIRECTION = np.array([-1.0] + [1.0] * 20, dtype=np.float64)


def _roban_heft_map(spec: RobotSpec | None = None) -> tuple[RobotSpec, JointIndexMap]:
    s = load_robot_spec("robot_roban_s17_21dof") if spec is None else spec
    heft_names = s.subsets["heft_policy_21dof"]
    return s, JointIndexMap(s.joint_names, heft_names)


def export_heft_deploy_csv(
    path: str | Path,
    q_traj_28: np.ndarray,
    dq_traj_27: np.ndarray | None = None,
    *,
    spec: RobotSpec | None = None,
) -> Path:
    """Export a Roban S17 trajectory (q: (T, 28) in SDK order, dq: (T, 27)) to a 49-column LejuLab HEFT CSV."""
    q = np.asarray(q_traj_28, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 28 or not np.all(np.isfinite(q)):
        raise ValueError(f"Expected finite q_traj_28 of shape (T, 28), got {q.shape}")
    if dq_traj_27 is None:
        dq_joints = np.zeros((q.shape[0], 21), dtype=np.float64)
    else:
        dq = np.asarray(dq_traj_27, dtype=np.float64)
        if dq.shape != (q.shape[0], 27) or not np.all(np.isfinite(dq)):
            raise ValueError(f"Expected finite dq_traj_27 of shape ({q.shape[0]}, 27), got {dq.shape}")
        dq_joints = dq[:, 6:]
    _, jmap = _roban_heft_map(spec)
    jpos_heft = jmap.to_dst(q[:, 7:]) * _HEFT_JOINT_DIRECTION
    jvel_heft = jmap.to_dst(dq_joints) * _HEFT_JOINT_DIRECTION
    mat = np.hstack([q[:, :7], jpos_heft, jvel_heft])
    header_cols = (
        ["body_pos_x", "body_pos_y", "body_pos_z", "body_quat_w", "body_quat_x", "body_quat_y", "body_quat_z"]
        + [f"joint_pos{i:02d}" for i in range(21)]
        + [f"joint_vel_{i:02d}" for i in range(21)]
    )
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(dst, mat, delimiter="\t", header="\t".join(header_cols), comments="")
    return dst


def load_heft_deploy_csv(
    path: str | Path,
    *,
    spec: RobotSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a 49-column LejuLab HEFT deploy CSV into `(q (T, 28), dq (T, 27))` in Roban S17 SDK order."""
    raw = np.loadtxt(Path(path), delimiter="\t", skiprows=1, ndmin=2)
    if raw.ndim != 2 or raw.shape[1] != 49 or not np.all(np.isfinite(raw)):
        raise ValueError(f"Expected finite 49-column HEFT deploy CSV, got {raw.shape}")
    pos = raw[:, 0:3]
    quat = raw[:, 3:7]
    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    if np.any(norms < 1e-9):
        raise ValueError("HEFT deploy CSV contains a zero-norm root quaternion")
    quat = quat / norms
    _, jmap = _roban_heft_map(spec)
    jpos_sdk = jmap.to_src(raw[:, 7:28] * _HEFT_JOINT_DIRECTION)
    jvel_sdk = jmap.to_src(raw[:, 28:49] * _HEFT_JOINT_DIRECTION)
    q = np.hstack([pos, quat, jpos_sdk])
    dq = np.hstack([np.zeros((raw.shape[0], 6), dtype=np.float64), jvel_sdk])
    return q, dq


def load_heft_deploy_references(
    path: str | Path,
    *,
    dt_s: float = 0.02,
    source: str = "replay",
    status: str = "tracking",
    spec: RobotSpec | None = None,
) -> list[RobotReference]:
    """Load a 49-column HEFT CSV directly as a list of 21-DoF RobotReference objects."""
    if not (math.isfinite(float(dt_s)) and float(dt_s) > 0.0):
        raise ValueError(f"dt_s must be finite and positive, got {dt_s}")
    q, dq = load_heft_deploy_csv(path, spec=spec)
    return [
        RobotReference.from_q_dq(
            q[i],
            dq[i],
            seq=i,
            t_capture_s=i * float(dt_s),
            status=status,
            source=source,
            n_joints=21,
        )
        for i in range(q.shape[0])
    ]


__all__ = ["export_heft_deploy_csv", "load_heft_deploy_csv", "load_heft_deploy_references"]
