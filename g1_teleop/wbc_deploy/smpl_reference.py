"""SMPL reference support of G1Controller (SONIC encoder_mode 'smpl', NEW 2026-11-20).

The controller's reference side (reference_guard.PolicyReferencePath: conditioning, loss fallback; CLUTCH / UNCLUTCH
blends; the yaw / XY alignment at engage) works on a vector [root xyz, root quaternion wxyz, body]. A RobotReference
gives body = 29 joint angles (q36); an SmplReference gives body = 23 root-local SMPL joint positions + 6 G1 wrist
angles (contracts.smpl.smpl_reference_to_vector, 82 values). This module supplies the two pieces that have no
joint-angle counterpart:

Stance  load_smpl_stance() -> SmplReference: the neutral upright SMPL-24 standing pose (arms lowered beside the torso,
        legs straight) of the SMPL-X neutral body with beta = 0, exactly SmplIkRetargeter.neutral_standing_reference()
        before any operator calibration (retargeting/smpl_ik.py; model file from configs/retarget_smpl_ik.json or
        G1_SMPLX_MODEL_PATH). It is what the policy is given in STANCE, the CLUTCH start, the UNCLUTCH end and the
        target of the loss fallback. Known difference to the offline benchmark (tools/smpl_sonic_benchmark.py), which
        used the operator's fitted beta for the stance: with output_shape_mode 'fitted_beta' the live reference has
        the operator's bone lengths and the stance the neutral ones, so CLUTCH and the fallback also blend the bone
        lengths (a few cm). Raises AssetMissing without the SMPL-X model file.
Gate    SmplAlignment: the pose-alignment gate (alignment.py, 重构方案 §5.3) in SMPL space. In 'g1' mode the gate
        compares the reference joints with the measured robot joints; an SMPL reference has no robot joints, so here
        the condition is: the direction of every included SMPL bone (parent joint -> joint, in the root-local frame)
        deviates from the same bone of the SMPL stance (the pose the robot is asked to hold in STANCE) by less than its
        threshold (rad). The gate itself (hold time, gaps, reasons, AlignmentStatus) is PoseAlignmentGate unchanged:
        it receives the bone angles as q_ref and zeros as q_meas. Bones are named after their child joint
        ('left_knee' = left_hip -> left_knee). Config: configs/wbc_controller.json pose_alignment_smpl.
Units   m, rad, s. Frame: SMPL root-local Z-up (contracts.smpl).
Failure Unknown bone / group names, non-positive thresholds, excluding every bone: ValueError. A zero-length bone
        (degenerate input) gives a NaN angle, which never passes the gate.
Verify  g1_teleop/tests/test_smpl_controller.py.
"""
from __future__ import annotations

import math

import numpy as np

from ..contracts.smpl import SMPL_24_NAMES, SMPL_24_PARENTS, SmplReference, smpl_vector_body
from .alignment import AlignmentConfig

BONES: tuple[str, ...] = SMPL_24_NAMES[1:]                     # child joint of each bone, 23 bones
BONE_GROUPS: dict[str, tuple[str, ...]] = {
    "legs": ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"),
    "feet": ("left_foot", "right_foot"),
    "spine": ("spine1", "spine2", "spine3", "neck", "head"),
    "collars": ("left_collar", "right_collar", "left_shoulder", "right_shoulder"),
    "arms": ("left_elbow", "right_elbow", "left_wrist", "right_wrist"),
    "hands": ("left_hand", "right_hand"),
}
assert sorted(sum(BONE_GROUPS.values(), ())) == sorted(BONES)


def load_smpl_stance(smpl_cfg: dict | None = None) -> SmplReference:
    """Neutral (beta = 0) SMPL-24 standing reference facing +X at the origin (see the module docstring)."""
    from ..retargeting.smpl_ik import SmplIkRetargeter

    return SmplIkRetargeter(smpl_cfg).neutral_standing_reference(status="stance", source="stance")


def bone_directions(joints_local_m: np.ndarray) -> np.ndarray:
    """(23, 3) unit bone directions (parent -> child) of (24, 3) SMPL joints; NaN rows for zero-length bones."""
    j = np.asarray(joints_local_m, dtype=np.float64)
    par = np.asarray(SMPL_24_PARENTS[1:], dtype=np.int64)
    v = j[1:] - j[par]
    n = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-6, v / n, np.nan)


class SmplAlignment:
    """Bone-angle condition of the SMPL pose-alignment gate (module docstring)."""

    def __init__(self, cfg: dict, stance: SmplReference) -> None:
        default = float(cfg.get("max_bone_angle_rad", 0.35))
        thr = np.full(len(BONES), default, dtype=np.float64)
        for group, value in (cfg.get("group_max_bone_angle_rad") or {}).items():
            if group not in BONE_GROUPS:
                raise ValueError(f"pose_alignment_smpl: unknown bone group {group!r} (known {tuple(BONE_GROUPS)})")
            for b in BONE_GROUPS[group]:
                thr[BONES.index(b)] = float(value)
        for bone, value in (cfg.get("bone_max_angle_rad") or {}).items():
            if bone not in BONES:
                raise ValueError(f"pose_alignment_smpl: unknown bone {bone!r}")
            thr[BONES.index(bone)] = float(value)
        included = np.ones(len(BONES), dtype=bool)
        for group in cfg.get("exclude_groups", []):
            if group not in BONE_GROUPS:
                raise ValueError(f"pose_alignment_smpl: unknown bone group {group!r}")
            for b in BONE_GROUPS[group]:
                included[BONES.index(b)] = False
        for bone in cfg.get("exclude_bones", []):
            if bone not in BONES:
                raise ValueError(f"pose_alignment_smpl: unknown bone {bone!r}")
            included[BONES.index(bone)] = False
        if not included.any():
            raise ValueError("pose_alignment_smpl excludes every bone")
        if not np.all(np.isfinite(thr[included])) or np.any(thr[included] <= 0.0):
            raise ValueError("pose_alignment_smpl thresholds must be finite and positive")
        thr[~included] = np.inf
        hold_s = float(cfg.get("hold_s", 1.0))
        gap = float(cfg.get("max_update_gap_s", 0.1))
        if not (math.isfinite(hold_s) and hold_s >= 0.0) or not (math.isfinite(gap) and gap > 0.0):
            raise ValueError("pose_alignment_smpl: hold_s must be >= 0 and max_update_gap_s > 0")
        self.config = AlignmentConfig(joint_names=BONES, thresholds_rad=thr, included=included, hold_s=hold_s,
                                      max_update_gap_s=gap, enabled=bool(cfg.get("enabled", True)))
        self.stance_dirs = bone_directions(np.asarray(stance.joints_local_m, dtype=np.float64))
        if not np.all(np.isfinite(self.stance_dirs)):
            raise ValueError("SMPL stance has a zero-length bone")
        self.zeros = np.zeros(len(BONES), dtype=np.float64)

    def bone_angles(self, body: np.ndarray) -> np.ndarray:
        """(23,) angle (rad) between each bone of a controller-vector body q[7:] and the same stance bone."""
        joints, _ = smpl_vector_body(body)
        d = bone_directions(joints)
        c = np.clip(np.sum(d * self.stance_dirs, axis=1), -1.0, 1.0)
        return np.arccos(c)
