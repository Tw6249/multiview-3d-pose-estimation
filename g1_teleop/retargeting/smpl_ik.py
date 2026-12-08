"""Causal real-time SMPL-24 kinematic IK fitter (Route 2 optional branch) for GEAR-SONIC Mode 2 ('smpl').

Maps markerless 4-camera Golden-27 3D keypoints (`Skeleton3D`) directly to canonical SMPL-24 root-local joint
positions and world root orientation (`SmplReference`), bypassing GMR -> 29-DoF G1 retargeting so SONIC's native
SMPL encoder (`encoder_mode='smpl'`) consumes human kinematics directly.

Contract
--------
Inputs:
  step(Skeleton3D): Golden-27 points (27, 3) in world W metres (+X fwd, +Y left, +Z up, floor z = 0);
                    NaN / valid False / n_views < min_views_for_new_motion = unobserved;
                    t_capture_s camera PTP seconds, strictly increasing.
Outputs:
  SmplReference (contracts.smpl):
    root_pos_m:      (3,) SMPL pelvis position in W (m).
    root_quat_wxyz:  (4,) unit quaternion [w, x, y, z] in W (identity = upright facing +X, +Y left, +Z up),
                     matching SONIC's `remove_smpl_base_rot(smpl_root_ytoz_up(q_yup))` convention.
    joints_local_m:  (24, 3) canonical SMPL-24 joint positions in per-frame root-local Z-up frame (m).
    wrist_q6_rad:    (6,) G1 wrist joint positions in SONIC IsaacLab order (zeros when wrist_q6_mode='zero').
    status:          'calibrating' | 'tracking' | 'no_valid_reference'.
    source:          'smpl_ik'.
  last_diagnostics (SmplStepDiagnostics): solve timing, IK cost, held limbs, calibration status, betas.
Method:
  1. Pure-NumPy SMPL-24 kinematic chain extracted from external `SMPLX_NEUTRAL.npz` (indices 0..21 plus
     left_middle1=28 -> left_hand and right_middle1=43 -> right_hand), rotated once from SMPL Y-up to Z-up local
     frame `(x, y, z)_zup = (z, x, y)_yup`.
  2. Causal operator calibration (`OperatorCalibration`, shared standing & plausibility rules with keypoint_ik/GMR):
     freezes standing segment medians, fits regularized SMPL shape vector `beta` (10,) to match operator segment
     lengths (thigh, shank, trunk, upper_arm, forearm; excluding COCO outer hip width to avoid internal acetabulum
     bias).
  3. Per-frame warm-started SO(3) Gauss-Newton / Levenberg-Marquardt IK over 60 active DOFs (pelvis translation 3 +
     19 active rotating joints x 3) using exact analytical Jacobians on bone-vector residuals (immune to COCO surface
     hip/shoulder/toe length offsets), anatomical hinge bounds (no knee/elbow hyperextension), posture priors, and
     temporal velocity regularization.
  4. Strict >= min_views_for_new_motion gate: missing/under-supported limbs or arm bone-length outliers are held at
     their last valid joint angles and smoothly blended back over `release_blend_s` upon re-acquisition.
Time Base:
  Strictly causal per frame (`t_capture_s`, no lookahead).
Failure Behavior:
  Missing SMPL-X model raises `AssetMissing`. Malformed config/input or non-increasing timestamps raise `ValueError`.
  Unobserved/rejected trunk holds last output with `status='no_valid_reference'`.
Runtime:
  Pure NumPy + SciPy (no torch, no mujoco, no mink; Python 3.10+ compatible).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..assets import AssetMissing
from ..config import load_config
from ..contracts.conventions import heading_quat_wxyz, quat_canonical_wxyz, quat_wxyz_from_matrix
from ..contracts.keypoints import KP, NUM_KEYPOINTS, TRUNK
from ..contracts.messages import Skeleton3D
from ..contracts.smpl import (
    N_SMPL_JOINTS,
    N_SMPL_WRISTS,
    SMPL_24_NAMES,
    SMPL_24_PARENTS,
    SMPL_IDX,
    SMPLX_TO_SMPL24_INDICES,
    SmplReference,
)
from .body_frames import deep_update
from .operator_calibration import CalibrationObservation, OperatorCalibration, OperatorCalibrationResult

# 19 active rotating joints in SMPL-24 (leaves 10, 11, 15, 22, 23 have no children in the 24-joint tree).
ACTIVE_ROT_JOINTS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
ACTIVE_ROT_SLOT: dict[int, int] = {j: i for i, j in enumerate(ACTIVE_ROT_JOINTS)}
N_ACTIVE_ROT = len(ACTIVE_ROT_JOINTS)  # 19
N_DOFS = 3 + 3 * N_ACTIVE_ROT          # 60

# Limb joint groups for hold / release blend
_LIMB_JOINTS: dict[str, tuple[int, ...]] = {
    "left_leg": (1, 4, 7),
    "right_leg": (2, 5, 8),
    "left_arm": (16, 18, 20),
    "right_arm": (17, 19, 21),
}

# Precomputed strict-ancestor masks: ANCESTORS[k] = tuple of active joint indices i that are strict ancestors of k.
def _build_ancestor_table() -> tuple[tuple[int, ...], ...]:
    table: list[tuple[int, ...]] = []
    for k in range(N_SMPL_JOINTS):
        anc: list[int] = []
        p = SMPL_24_PARENTS[k]
        while p >= 0:
            if p in ACTIVE_ROT_SLOT:
                anc.append(p)
            p = SMPL_24_PARENTS[p]
        table.append(tuple(anc))
    return tuple(table)


_STRICT_ANCESTORS: tuple[tuple[int, ...], ...] = _build_ancestor_table()
_ACTIVE_IDX_ARR: np.ndarray = np.asarray(ACTIVE_ROT_JOINTS, dtype=np.int64)
_ANCESTOR_MASK: np.ndarray = np.zeros((N_SMPL_JOINTS, N_ACTIVE_ROT), dtype=np.float64)
for _k in range(N_SMPL_JOINTS):
    for _anc in _STRICT_ANCESTORS[_k]:
        _ANCESTOR_MASK[_k, ACTIVE_ROT_SLOT[_anc]] = 1.0


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def _so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map so(3) -> SO(3)."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-8:
        W = _skew(w)
        return np.eye(3, dtype=np.float64) + W + 0.5 * (W @ W)
    u = w / theta
    K = _skew(u)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) axis-angle vector."""
    tr = float(np.trace(R))
    cos_t = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_t)
    if theta < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if theta > math.pi - 1e-5:
        return Rotation.from_matrix(R).as_rotvec()
    s = 0.5 * theta / math.sin(theta)
    return s * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)


def _so3_inv_right_jacobian(r: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian J_r^{-1}(r) on SO(3) for log(R_ref^T R exp(dw)) ~ r + J_r^{-1}(r) dw."""
    theta = float(np.linalg.norm(r))
    K = _skew(r)
    if theta < 1e-4:
        return np.eye(3, dtype=np.float64) + 0.5 * K + (1.0 / 12.0) * (K @ K)
    half = 0.5 * theta
    cot_half = math.cos(half) / math.sin(half)
    c = (1.0 / (theta * theta)) - (cot_half / (2.0 * theta))
    return np.eye(3, dtype=np.float64) + 0.5 * K + c * (K @ K)


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return (v / n) if (math.isfinite(n) and n > 1e-6) else None


def resolve_smpl_ik_config(cfg: dict | None = None) -> dict:
    """Load `retarget_smpl_ik.json` and merge shared sections from `retarget_keypoint_ik.json`."""
    raw = copy.deepcopy(load_config("retarget_smpl_ik") if cfg is None else cfg)
    shared_name = raw.get("shared_config")
    if shared_name:
        shared = load_config(str(shared_name))
        for k in raw.get("shared_keys", ()):
            if k in shared and k not in raw:
                raw[k] = copy.deepcopy(shared[k])
        overrides = raw.get("shared_overrides") or {}
        if overrides:
            deep_update(raw, overrides)
    return raw


class Smpl24BodyModel:
    """Pure-NumPy SMPL-24 kinematic skeleton extracted from an external `SMPLX_NEUTRAL.npz` file.

    Coordinates are converted once on load from SMPL Y-up to SONIC Z-up local frame:
      (x, y, z)_zup = (z, x, y)_yup  ->  +X forward, +Y left, +Z up.
    """

    def __init__(self, npz_path: str | Path, *, num_betas: int = 10) -> None:
        self.path = Path(npz_path).expanduser()
        if not self.path.exists():
            raise AssetMissing(
                f"SMPL-X neutral model not found at {self.path}. Set G1_SMPLX_MODEL_PATH or "
                f"retarget_smpl_ik.json 'smplx_model_path' to a valid SMPLX_NEUTRAL.npz."
            )
        self.num_betas = int(num_betas)
        data = np.load(self.path, allow_pickle=True)
        for req in ("J_regressor", "v_template", "shapedirs"):
            if req not in data.files:
                raise ValueError(f"{self.path} missing required SMPL-X key {req!r}")
        j_reg = np.asarray(data["J_regressor"], dtype=np.float64)[list(SMPLX_TO_SMPL24_INDICES)]  # (24, V)
        v_tmpl = np.asarray(data["v_template"], dtype=np.float64)                                 # (V, 3)
        shapedirs = np.asarray(data["shapedirs"][:, :, : self.num_betas], dtype=np.float64)       # (V, 3, B)

        j0_yup = j_reg @ v_tmpl                                                                   # (24, 3)
        js_yup = np.einsum("jv,vcb->jcb", j_reg, shapedirs)                                       # (24, 3, B)
        # Convert Y-up (+X left, +Y up, +Z fwd) -> Z-up (+X fwd, +Y left, +Z up) via cyclic (z, x, y)
        self.j_template = (j0_yup - j0_yup[0:1])[:, [2, 0, 1]].copy()                             # (24, 3)
        self.j_shapedirs = (js_yup - js_yup[0:1])[:, [2, 0, 1], :].copy()                         # (24, 3, B)
        self.parents = SMPL_24_PARENTS

    def rest_joints(self, betas: np.ndarray | None = None) -> np.ndarray:
        """Rest-pose (24, 3) joint positions in root-local Z-up frame (m), pelvis at origin."""
        if betas is None:
            return self.j_template.copy()
        b = np.asarray(betas, dtype=np.float64).reshape(self.num_betas)
        j = self.j_template + np.einsum("jcb,b->jc", self.j_shapedirs, b)
        return j - j[0:1]

    def rest_offsets(self, betas: np.ndarray | None = None) -> np.ndarray:
        """(24, 3) parent-to-child bone offset vectors in rest pose (row 0 is zero)."""
        j = self.rest_joints(betas)
        off = np.zeros((N_SMPL_JOINTS, 3), dtype=np.float64)
        for k in range(1, N_SMPL_JOINTS):
            off[k] = j[k] - j[self.parents[k]]
        return off

    def segment_lengths(self, betas: np.ndarray | None = None) -> dict[str, float]:
        """Standard anatomical segment lengths (m) of the rest skeleton under `betas`."""
        j = self.rest_joints(betas)
        mid_hip = 0.5 * (j[1] + j[2])
        mid_sh = 0.5 * (j[16] + j[17])
        return {
            "hip_width": float(np.linalg.norm(j[1] - j[2])),
            "shoulder_width": float(np.linalg.norm(j[16] - j[17])),
            "trunk": float(np.linalg.norm(mid_sh - mid_hip)),
            "thigh": 0.5 * (float(np.linalg.norm(j[4] - j[1])) + float(np.linalg.norm(j[5] - j[2]))),
            "shank": 0.5 * (float(np.linalg.norm(j[7] - j[4])) + float(np.linalg.norm(j[8] - j[5]))),
            "foot": 0.5 * (float(np.linalg.norm(j[10] - j[7])) + float(np.linalg.norm(j[11] - j[8]))),
            "upper_arm": 0.5 * (float(np.linalg.norm(j[18] - j[16])) + float(np.linalg.norm(j[19] - j[17]))),
            "forearm": 0.5 * (float(np.linalg.norm(j[20] - j[18])) + float(np.linalg.norm(j[21] - j[19]))),
            "hand": 0.5 * (float(np.linalg.norm(j[22] - j[20])) + float(np.linalg.norm(j[23] - j[21]))),
            "head": float(np.linalg.norm(j[15] - mid_sh)),
            "leg_reach": 0.5 * (float(np.linalg.norm(j[7] - j[1])) + float(np.linalg.norm(j[8] - j[2]))),
            "arm_reach": 0.5 * (float(np.linalg.norm(j[20] - j[16])) + float(np.linalg.norm(j[21] - j[17]))),
        }

    def fit_betas_from_segments(
        self,
        observed_segments_m: dict[str, float],
        *,
        beta_reg: float = 0.08,
        beta_clip: float = 2.5,
        fit_segments: tuple[str, ...] = ("thigh", "shank", "trunk", "upper_arm", "forearm"),
    ) -> np.ndarray:
        """Fit regularized SMPL shape vector `beta` (num_betas,) to match measured standing bone lengths."""
        names = [s for s in fit_segments if s in observed_segments_m and math.isfinite(observed_segments_m[s])]
        if not names:
            return np.zeros(self.num_betas, dtype=np.float64)
        beta = np.zeros(self.num_betas, dtype=np.float64)
        eps = 1e-4
        for _ in range(6):
            cur = self.segment_lengths(beta)
            r = np.array([cur[s] - observed_segments_m[s] for s in names], dtype=np.float64)
            J = np.zeros((len(names), self.num_betas), dtype=np.float64)
            for b in range(self.num_betas):
                bp = beta.copy()
                bp[b] += eps
                cp = self.segment_lengths(bp)
                for row, s in enumerate(names):
                    J[row, b] = (cp[s] - cur[s]) / eps
            H = J.T @ J + float(beta_reg) * np.eye(self.num_betas, dtype=np.float64)
            g = J.T @ r + float(beta_reg) * beta
            step = -np.linalg.solve(H, g)
            beta = np.clip(beta + step, -float(beta_clip), float(beta_clip))
            if float(np.linalg.norm(step)) < 1e-5:
                break
        return beta

    def fk_world(
        self,
        transl: np.ndarray,
        R_local: np.ndarray,
        offsets: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics in world W.

        Args:
            transl:  (3,) pelvis world position (m).
            R_local: (24, 3, 3) local joint rotation matrices (R_local[0] = pelvis world rotation).
            offsets: (24, 3) rest-pose bone offsets from `rest_offsets(betas)`.
        Returns:
            pos:      (24, 3) world joint positions (m).
            R_global: (24, 3, 3) world joint orientations.
        """
        pos = np.empty((N_SMPL_JOINTS, 3), dtype=np.float64)
        R_g = np.empty((N_SMPL_JOINTS, 3, 3), dtype=np.float64)
        pos[0] = transl
        R_g[0] = R_local[0]
        for j in range(1, N_SMPL_JOINTS):
            p = self.parents[j]
            pos[j] = pos[p] + R_g[p] @ offsets[j]
            R_g[j] = R_g[p] @ R_local[j]
        return pos, R_g

    def fk_local(self, R_local: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """Root-local (24, 3) SMPL joint positions in Z-up frame (pelvis at origin, R_global[0] = I)."""
        R_loc0 = R_local.copy()
        R_loc0[0] = np.eye(3, dtype=np.float64)
        pos, _ = self.fk_world(np.zeros(3, dtype=np.float64), R_loc0, offsets)
        return pos

    def position_jacobians(self, pos: np.ndarray, R_global: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobians `(24, 3, 60)` of world joint positions w.r.t. `[d_transl, d_phi_active]`.

        Perturbation convention: `transl <- transl + d_transl`, `R_local[i] <- R_local[i] @ exp(d_phi_i)`.
        """
        J = np.zeros((N_SMPL_JOINTS, 3, N_DOFS), dtype=np.float64)
        J[:, 0, 0] = 1.0
        J[:, 1, 1] = 1.0
        J[:, 2, 2] = 1.0
        # d[k, s] = pos[k] - pos[anc_s]  -> shape (24, 19, 3)
        d = pos[:, None, :] - pos[_ACTIVE_IDX_ARR][None, :, :]
        Rg = R_global[_ACTIVE_IDX_ARR]  # (19, 3, 3)
        # (-d x Rg[:, :, c])_axis = -(d_b * Rg_c - d_c * Rg_b) = np.cross(Rg, d) along axis 1!
        # Let's compute exact -[d]_x @ Rg for all (24, 19, 3, 3) vectorized:
        # Row 0: [ 0,   d2, -d1] @ Rg
        # Row 1: [-d2,  0,   d0] @ Rg
        # Row 2: [ d1, -d0,  0 ] @ Rg
        dx, dy, dz = d[:, :, 0:1], d[:, :, 1:2], d[:, :, 2:3]  # (24, 19, 1)
        r0, r1, r2 = Rg[None, :, 0, :], Rg[None, :, 1, :], Rg[None, :, 2, :]  # (1, 19, 3)
        m = _ANCESTOR_MASK[:, :, None]  # (24, 19, 1)
        J_rot = np.empty((N_SMPL_JOINTS, 3, N_ACTIVE_ROT, 3), dtype=np.float64)
        J_rot[:, 0, :, :] = m * (dz * r1 - dy * r2)
        J_rot[:, 1, :, :] = m * (dx * r2 - dz * r0)
        J_rot[:, 2, :, :] = m * (dy * r0 - dx * r1)
        J[:, :, 3:] = J_rot.reshape(N_SMPL_JOINTS, 3, 3 * N_ACTIVE_ROT)
        return J

    def neutral_standing_rotations(self) -> np.ndarray:
        """(24, 3, 3) relaxed standing local rotations (arms lowered beside torso, legs straight)."""
        R = np.broadcast_to(np.eye(3, dtype=np.float64), (N_SMPL_JOINTS, 3, 3)).copy()
        R[SMPL_IDX["left_shoulder"]] = _so3_exp(np.array([-1.25, 0.0, 0.0]))
        R[SMPL_IDX["right_shoulder"]] = _so3_exp(np.array([+1.25, 0.0, 0.0]))
        R[SMPL_IDX["left_elbow"]] = _so3_exp(np.array([0.0, 0.0, -0.25]))
        R[SMPL_IDX["right_elbow"]] = _so3_exp(np.array([0.0, 0.0, +0.25]))
        return R


@dataclass
class SmplStepDiagnostics:
    status: str = "calibrating"
    held_groups: tuple[str, ...] = ()
    solve_ms: float = 0.0
    total_ms: float = 0.0
    ik_cost: float = math.nan
    iterations: int = 0
    calibration_state: str = "waiting"
    calibration: CalibrationObservation | None = None
    betas: np.ndarray | None = None
    reasons: tuple[str, ...] = ()


class SmplIkRetargeter:
    """Causal per-frame Skeleton3D -> SmplReference kinematic IK fitter for SONIC Mode 2."""

    name = "smpl_ik"

    def __init__(
        self,
        cfg: dict | None = None,
        *,
        body_model: Smpl24BodyModel | None = None,
        smplx_model_path: str | Path | None = None,
    ) -> None:
        self.cfg = resolve_smpl_ik_config(cfg)
        shape_cfg = self.cfg["shape_calibration"]
        num_betas = int(shape_cfg.get("num_betas", 10))
        if body_model is not None:
            self.body_model = body_model
        else:
            env_key = str(self.cfg.get("smplx_model_env", "G1_SMPLX_MODEL_PATH"))
            path = smplx_model_path or os.environ.get(env_key) or self.cfg["smplx_model_path"]
            self.body_model = Smpl24BodyModel(path, num_betas=num_betas)

        self.min_views = int(self.cfg.get("min_views_for_new_motion", 3))
        self.output_shape_mode = str(self.cfg.get("output_shape_mode", "fitted_beta"))
        if self.output_shape_mode not in ("fitted_beta", "neutral_beta"):
            raise ValueError(f"output_shape_mode must be 'fitted_beta' or 'neutral_beta', got {self.output_shape_mode!r}")
        self.use_hand_targets = bool(self.cfg.get("use_hand_targets", False))
        self.pelvis_trunk_share = float(self.cfg.get("pelvis_trunk_share", 0.5))
        self.release_blend_s = float(self.cfg.get("release_blend_s", 0.3))
        self.startup_blend_s = float(self.cfg.get("startup_blend_s", 0.5))

        # OperatorCalibration (using nominal human leg length as reference scale)
        neutral_segs = self.body_model.segment_lengths(None)
        nom_leg = neutral_segs["thigh"] + neutral_segs["shank"]
        self.calibration = OperatorCalibration(
            self.cfg["operator_calibration"],
            self.cfg.get("frame_plausibility"),
            robot_leg_length_m=nom_leg,
        )
        self.arm_gate_cfg = self.cfg.get("arm_gate") or {}

        self._neutral_offsets = self.body_model.rest_offsets(None)
        self._neutral_stand_R = self.body_model.neutral_standing_rotations()
        self._neutral_stand_joints_local = self.body_model.fk_local(self._neutral_stand_R, self._neutral_offsets)
        self._neutral_hip_z = float(-0.5 * (self._neutral_stand_joints_local[10, 2] + self._neutral_stand_joints_local[11, 2]))

        self.last_diagnostics = SmplStepDiagnostics()
        self.reset()

    def reset(self) -> None:
        self.calibration.reset()
        self.betas = np.zeros(self.body_model.num_betas, dtype=np.float64)
        self._fit_offsets = self._neutral_offsets.copy()
        self._out_offsets = self._neutral_offsets.copy()
        self._fit_segs = self.body_model.segment_lengths(None)
        self._R_state = self._neutral_stand_R.copy()
        self._transl_state = np.array([0.0, 0.0, self._neutral_hip_z], dtype=np.float64)
        self._R_published = self._neutral_stand_R.copy()
        self._last_ref: SmplReference | None = None
        self._last_t: float | None = None
        self._track_start_t: float | None = None
        self._startup_R0: np.ndarray | None = None
        self._startup_transl0: np.ndarray | None = None
        self._prev_held: set[str] = set()
        self._blend_start: dict[str, tuple[float, dict[int, np.ndarray]]] = {}
        self._warm_initialized = False
        self.last_diagnostics = SmplStepDiagnostics()

    def neutral_standing_reference(
        self,
        *,
        root_xy: tuple[float, float] = (0.0, 0.0),
        yaw_rad: float = 0.0,
        seq: int = 0,
        t_capture_s: float = 0.0,
        status: str = "stance",
        source: str = "stance",
    ) -> SmplReference:
        """Neutral upright SMPL-24 standing reference (arms lowered, facing `yaw_rad`)."""
        R_root = _so3_exp(np.array([0.0, 0.0, float(yaw_rad)]))
        q_wxyz = quat_canonical_wxyz(quat_wxyz_from_matrix(R_root))
        jl = self.body_model.fk_local(self._neutral_stand_R, self._out_offsets)
        return SmplReference(
            seq=int(seq),
            t_capture_s=float(t_capture_s),
            t_host_publish_s=math.nan,
            root_pos_m=np.array([float(root_xy[0]), float(root_xy[1]), self._neutral_hip_z], dtype=np.float64),
            root_quat_wxyz=q_wxyz,
            joints_local_m=jl,
            wrist_q6_rad=np.zeros(N_SMPL_WRISTS, dtype=np.float64),
            status=status,
            source=source,
        )

    def _on_calibrated(self, res: OperatorCalibrationResult) -> None:
        obs: dict[str, float] = {}
        segs = res.segment_lengths_m
        for key, a, b in (
            ("thigh", "left_thigh", "right_thigh"),
            ("shank", "left_shank", "right_shank"),
            ("upper_arm", "left_upper_arm", "right_upper_arm"),
            ("forearm", "left_forearm", "right_forearm"),
        ):
            vals = [segs[k] for k in (a, b) if k in segs and math.isfinite(segs[k])]
            if vals:
                obs[key] = float(np.mean(vals))
        if math.isfinite(res.torso_length_m) and res.torso_length_m > 0.1:
            obs["trunk"] = float(res.torso_length_m)
        scfg = self.cfg["shape_calibration"]
        self.betas = self.body_model.fit_betas_from_segments(
            obs,
            beta_reg=float(scfg.get("beta_reg", 0.08)),
            beta_clip=float(scfg.get("beta_clip", 2.5)),
            fit_segments=tuple(scfg.get("fit_segments", ("thigh", "shank", "trunk", "upper_arm", "forearm"))),
        )
        self._fit_offsets = self.body_model.rest_offsets(self.betas)
        self._fit_segs = self.body_model.segment_lengths(self.betas)
        if self.output_shape_mode == "neutral_beta":
            self._out_offsets = self._neutral_offsets.copy()
        else:
            self._out_offsets = self._fit_offsets.copy()

    def _observed_mask(self, sk: Skeleton3D) -> np.ndarray:
        return (
            np.asarray(sk.valid, dtype=bool)
            & (np.asarray(sk.n_views, dtype=np.int64) >= self.min_views)
            & np.all(np.isfinite(sk.points_m), axis=1)
        )

    def _arm_ok(self, side: str, pts: np.ndarray, obs: np.ndarray, cal: OperatorCalibrationResult) -> bool:
        sh, el, wr = KP[f"{side}_shoulder"], KP[f"{side}_elbow"], KP[f"{side}_wrist"]
        if not (obs[sh] and obs[el] and obs[wr]):
            return False
        if not self.arm_gate_cfg.get("enabled", True):
            return True
        lo = float(self.arm_gate_cfg.get("length_ratio_min", 0.55))
        hi = float(self.arm_gate_cfg.get("length_ratio_max", 1.45))
        min_n = int(self.arm_gate_cfg.get("min_calibration_samples", 5))
        for seg, a, b in (("upper_arm", sh, el), ("forearm", el, wr)):
            d = float(np.linalg.norm(pts[b] - pts[a]))
            if not (math.isfinite(d) and d > 1e-4):
                return False
            k = f"{side}_{seg}"
            med = cal.segment_lengths_m.get(k)
            if med is not None and cal.segment_sample_counts.get(k, 0) >= min_n:
                if not (lo * med <= d <= hi * med):
                    return False
        return True

    def _clamp_local_rotations(self, R_local: np.ndarray) -> None:
        """Project body joint rotations onto anatomical hinge / angle bounds (modifies R_local in place)."""
        lim = self.cfg["ik"]["joint_limits_rad"]
        k_min = float(lim.get("knee_flex_min", 0.0))
        k_max = float(lim.get("knee_flex_max", 2.5))
        e_min = float(lim.get("elbow_flex_min", 0.0))
        e_max = float(lim.get("elbow_flex_max", 2.6))
        a_max = float(lim.get("ankle_abs_max", 0.9))
        sp_max = float(lim.get("spine_abs_max", 0.7))
        col_max = float(lim.get("collar_abs_max", 0.45))
        nk_max = float(lim.get("neck_abs_max", 0.85))
        wr_max = float(lim.get("wrist_abs_max", 1.1))

        # Knees (4, 5): hinge flexion around +Y, zero hyperextension
        for j in (4, 5):
            aa = _so3_log(R_local[j])
            aa[0] = float(np.clip(aa[0], -0.15, 0.15))
            aa[1] = float(np.clip(aa[1], k_min, k_max))
            aa[2] = float(np.clip(aa[2], -0.15, 0.15))
            R_local[j] = _so3_exp(aa)

        # Left elbow (18): flexion around -Z; Right elbow (19): flexion around +Z
        aa_l = _so3_log(R_local[18])
        aa_l[0] = float(np.clip(aa_l[0], -0.2, 0.2))
        aa_l[1] = float(np.clip(aa_l[1], -0.2, 0.2))
        aa_l[2] = float(np.clip(aa_l[2], -e_max, -e_min))
        R_local[18] = _so3_exp(aa_l)

        aa_r = _so3_log(R_local[19])
        aa_r[0] = float(np.clip(aa_r[0], -0.2, 0.2))
        aa_r[1] = float(np.clip(aa_r[1], -0.2, 0.2))
        aa_r[2] = float(np.clip(aa_r[2], e_min, e_max))
        R_local[19] = _so3_exp(aa_r)

        for group, bound in (((3, 6, 9), sp_max), ((13, 14), col_max), ((12,), nk_max), ((7, 8), a_max), ((20, 21), wr_max)):
            for j in group:
                aa = _so3_log(R_local[j])
                n = float(np.linalg.norm(aa))
                if n > bound:
                    R_local[j] = _so3_exp(aa * (bound / n))

    def _solve_ik(
        self,
        pts: np.ndarray,
        obs: np.ndarray,
        R_pelvis_init: np.ndarray,
        held_limbs: set[str],
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Warm-started SO(3) Gauss-Newton / LM solve over 60 DOFs using analytical bone-vector Jacobians."""
        ik_cfg = self.cfg["ik"]
        w_cfg = ik_cfg["weights"]
        p_cfg = ik_cfg["pose_prior"]
        v_cfg = ik_cfg["velocity_reg"]
        segs = self._fit_segs
        offsets = self._fit_offsets

        # Build vector/position tasks: each entry is (kind, args, target_vec (3,), weight)
        # kind == 'mid_hip': 0.5*(p[1]+p[2]) -> target
        # kind == 'vec':     p[c] - p[p]     -> target
        # kind == 'trunk':   0.5*(p[16]+p[17]) - 0.5*(p[1]+p[2]) -> target
        # kind == 'head':    p[15] - 0.5*(p[16]+p[17]) -> target
        tasks: list[tuple[str, tuple[int, ...], np.ndarray, float]] = []

        lh, rh = pts[KP["left_hip"]], pts[KP["right_hip"]]
        ls, rs = pts[KP["left_shoulder"]], pts[KP["right_shoulder"]]
        mid_hip = 0.5 * (lh + rh)
        mid_sh = 0.5 * (ls + rs)
        tasks.append(("mid_hip", (1, 2), mid_hip, float(w_cfg["mid_hip_pos"])))

        u_hip = _unit(lh - rh)
        if u_hip is not None:
            tasks.append(("vec", (1, 2), segs["hip_width"] * u_hip, float(w_cfg["hip_line_dir"])))
        u_trunk = _unit(mid_sh - mid_hip)
        if u_trunk is not None:
            tasks.append(("trunk", (16, 17, 1, 2), segs["trunk"] * u_trunk, float(w_cfg["trunk_vec"])))
        u_sh = _unit(ls - rs)
        if u_sh is not None:
            tasks.append(("vec", (16, 17), segs["shoulder_width"] * u_sh, float(w_cfg["shoulder_line_dir"])))

        # Legs
        ankle_foot_obs = {"left": False, "right": False}
        for side, h_s, k_s, a_s, f_s in (("left", 1, 4, 7, 10), ("right", 2, 5, 8, 11)):
            if f"{side}_leg" in held_limbs:
                continue
            kh, kk, ka = KP[f"{side}_hip"], KP[f"{side}_knee"], KP[f"{side}_ankle"]
            u_th = _unit(pts[kk] - pts[kh])
            u_shk = _unit(pts[ka] - pts[kk])
            if u_th is not None:
                tasks.append(("vec", (k_s, h_s), segs["thigh"] * u_th, float(w_cfg["thigh"])))
            if u_shk is not None:
                tasks.append(("vec", (a_s, k_s), segs["shank"] * u_shk, float(w_cfg["shank"])))
            # Combined hip->ankle reach vector prevents knee-bending drift when thigh+shank lengths differ slightly
            if u_th is not None and u_shk is not None:
                v_reach = segs["thigh"] * u_th + segs["shank"] * u_shk
                tasks.append(("vec", (a_s, h_s), v_reach, float(w_cfg["leg_reach"])))
            # Foot direction (ankle -> mid_toe)
            bt, st = KP[f"{side}_big_toe"], KP[f"{side}_small_toe"]
            toes = [pts[i] for i in (bt, st) if obs[i]]
            if toes:
                mid_toe = np.mean(toes, axis=0)
                u_ft = _unit(mid_toe - pts[ka])
                if u_ft is not None:
                    tasks.append(("vec", (f_s, a_s), segs["foot"] * u_ft, float(w_cfg["foot"])))
                    ankle_foot_obs[side] = True

        # Arms
        wrist_hand_obs = {"left": False, "right": False}
        for side, s_s, e_s, w_s, h_s in (("left", 16, 18, 20, 22), ("right", 17, 19, 21, 23)):
            if f"{side}_arm" in held_limbs:
                continue
            ks, ke, kw = KP[f"{side}_shoulder"], KP[f"{side}_elbow"], KP[f"{side}_wrist"]
            u_ua = _unit(pts[ke] - pts[ks])
            u_fa = _unit(pts[kw] - pts[ke])
            if u_ua is not None:
                tasks.append(("vec", (e_s, s_s), segs["upper_arm"] * u_ua, float(w_cfg["upper_arm"])))
            if u_fa is not None:
                tasks.append(("vec", (w_s, e_s), segs["forearm"] * u_fa, float(w_cfg["forearm"])))
            if u_ua is not None and u_fa is not None:
                v_reach = segs["upper_arm"] * u_ua + segs["forearm"] * u_fa
                tasks.append(("vec", (w_s, s_s), v_reach, float(w_cfg["arm_reach"])))
            if self.use_hand_targets:
                im, pm = KP[f"{side}_index_mcp"], KP[f"{side}_pinky_mcp"]
                mcps = [pts[i] for i in (im, pm) if obs[i]]
                if mcps:
                    u_hd = _unit(np.mean(mcps, axis=0) - pts[kw])
                    if u_hd is not None:
                        tasks.append(("vec", (h_s, w_s), segs["hand"] * u_hd, float(w_cfg["hand"])))
                        wrist_hand_obs[side] = True

        # Head (mid-ear if both >=3v, else nose if >=3v)
        le, re = KP["left_ear"], KP["right_ear"]
        head_pt = None
        if obs[le] and obs[re]:
            head_pt = 0.5 * (pts[le] + pts[re])
        elif obs[KP["nose"]]:
            head_pt = pts[KP["nose"]]
        if head_pt is not None:
            u_hd = _unit(head_pt - mid_sh)
            if u_hd is not None:
                tasks.append(("head", (15, 16, 17), segs["head"] * u_hd, float(w_cfg["head"])))

        # Per-joint prior weights (3,) on axis-angle components (x, y, z) and velocity weights (scalar)
        prior_w = np.zeros((N_ACTIVE_ROT, 3), dtype=np.float64)
        vel_w = np.zeros(N_ACTIVE_ROT, dtype=np.float64)
        held_joint_set: set[int] = set()
        for limb in held_limbs:
            held_joint_set.update(_LIMB_JOINTS[limb])

        for slot, j in enumerate(ACTIVE_ROT_JOINTS):
            if j == 0:
                vel_w[slot] = float(v_cfg["root_rot"])
            elif j in (3, 6, 9):
                prior_w[slot] = float(p_cfg["spine"])
                vel_w[slot] = float(v_cfg["spine"])
            elif j in (13, 14):
                prior_w[slot] = float(p_cfg["collar"])
                vel_w[slot] = float(v_cfg["collar"])
            elif j == 12:
                prior_w[slot] = float(p_cfg["neck"])
                vel_w[slot] = float(v_cfg["neck"])
            elif j in (1, 2):
                # Hip: Z is axial twist, X/Y are roll/pitch
                prior_w[slot] = [float(p_cfg["hip_flex_abd"]), float(p_cfg["hip_flex_abd"]), float(p_cfg["hip_twist"])]
                vel_w[slot] = float(v_cfg["hip"])
            elif j in (4, 5):
                # Knee: Y is hinge flexion, X/Z strongly penalized
                prior_w[slot] = [float(p_cfg["knee_nonhinge"]), float(p_cfg["knee_flex"]), float(p_cfg["knee_nonhinge"])]
                vel_w[slot] = float(v_cfg["knee"])
            elif j in (7, 8):
                side = "left" if j == 7 else "right"
                prior_w[slot] = float(p_cfg["ankle_observed"] if ankle_foot_obs[side] else p_cfg["ankle_unobserved"])
                vel_w[slot] = float(v_cfg["ankle"])
            elif j in (16, 17):
                # Shoulder: Y is axial twist (along arm in T-pose), X/Z are swing
                prior_w[slot] = [float(p_cfg["shoulder_swing"]), float(p_cfg["shoulder_twist"]), float(p_cfg["shoulder_swing"])]
                vel_w[slot] = float(v_cfg["shoulder"])
            elif j in (18, 19):
                # Elbow: Z is hinge flexion, X/Y strongly penalized
                prior_w[slot] = [float(p_cfg["elbow_nonhinge"]), float(p_cfg["elbow_nonhinge"]), float(p_cfg["elbow_flex"])]
                vel_w[slot] = float(v_cfg["elbow"])
            elif j in (20, 21):
                side = "left" if j == 20 else "right"
                prior_w[slot] = float(p_cfg["wrist_observed"] if wrist_hand_obs[side] else p_cfg["wrist_unobserved"])
                vel_w[slot] = float(v_cfg["wrist"])

        # Initialize state (warm start or first frame from pelvis measurement)
        R_prev = self._R_state.copy()
        if not self._warm_initialized:
            R_cur = self._neutral_stand_R.copy()
            R_cur[0] = R_pelvis_init.copy()
            transl_cur = mid_hip - R_cur[0] @ (0.5 * (offsets[1] + offsets[2]))
            vel_scale = 0.0
        else:
            R_cur = R_prev.copy()
            transl_cur = self._transl_state.copy()
            vel_scale = 1.0

        # Freeze held limb joints to their previous values (strong lock + zero residual)
        R_prior_target = np.broadcast_to(np.eye(3, dtype=np.float64), (N_SMPL_JOINTS, 3, 3)).copy()
        # Use relaxed standing arms as mild shoulder posture prior instead of T-pose!
        R_prior_target[16] = self._neutral_stand_R[16]
        R_prior_target[17] = self._neutral_stand_R[17]

        w_pelvis_ori = float(w_cfg.get("pelvis_heading_prior", 1.2))
        max_iter = int(ik_cfg.get("max_iter", 10))
        tol_step = float(ik_cfg.get("tol_step", 1e-4))
        lm_damp = float(ik_cfg.get("lm_damping", 1e-2))

        # Build pre-indexed linear selector matrix S (n_tasks, 24) so pred = S @ pos and J_tasks = einsum('tk,kcd->tcd', S, J_pos)
        n_tasks = len(tasks)
        S_mat = np.zeros((n_tasks, N_SMPL_JOINTS), dtype=np.float64)
        targets_mat = np.zeros((n_tasks, 3), dtype=np.float64)
        weights_vec = np.zeros(n_tasks, dtype=np.float64)
        for t_idx, (kind, idx_t, target, w) in enumerate(tasks):
            targets_mat[t_idx] = target
            weights_vec[t_idx] = w
            if kind == "mid_hip":
                S_mat[t_idx, idx_t[0]] = 0.5
                S_mat[t_idx, idx_t[1]] = 0.5
            elif kind == "vec":
                S_mat[t_idx, idx_t[0]] = 1.0
                S_mat[t_idx, idx_t[1]] = -1.0
            elif kind == "trunk":
                S_mat[t_idx, idx_t[0]] = 0.5
                S_mat[t_idx, idx_t[1]] = 0.5
                S_mat[t_idx, idx_t[2]] = -0.5
                S_mat[t_idx, idx_t[3]] = -0.5
            else:  # head
                S_mat[t_idx, idx_t[0]] = 1.0
                S_mat[t_idx, idx_t[1]] = -0.5
                S_mat[t_idx, idx_t[2]] = -0.5
        w_flat = np.repeat(weights_vec, 3)

        final_cost = 0.0
        n_iters = 0
        for it in range(max_iter):
            n_iters = it + 1
            pos, R_g = self.body_model.fk_world(transl_cur, R_cur, offsets)
            J_pos = self.body_model.position_jacobians(pos, R_g)

            # 1. Keypoint / bone-vector tasks (single vectorized BLAS pass)
            r_mat = (S_mat @ pos) - targets_mat                          # (T, 3)
            r_flat = r_mat.reshape(-1)                                   # (3T,)
            J_task = np.tensordot(S_mat, J_pos, axes=([1], [0])).reshape(3 * n_tasks, N_DOFS)
            wJ = w_flat[:, None] * J_task
            H = J_task.T @ wJ
            g = wJ.T @ r_flat
            cost = 0.5 * float(np.dot(r_flat, w_flat * r_flat))

            # 2. Soft pelvis orientation prior (breaks 180 deg symmetry, anchors yaw/pitch gently)
            if w_pelvis_ori > 0.0:
                r_ori = _so3_log(R_pelvis_init.T @ R_cur[0])
                Jr = _so3_inv_right_jacobian(r_ori)
                cost += 0.5 * w_pelvis_ori * float(r_ori @ r_ori)
                H[3:6, 3:6] += w_pelvis_ori * (Jr.T @ Jr)
                g[3:6] += w_pelvis_ori * (Jr.T @ r_ori)

            # 3. Pose prior & temporal velocity damping on active joints
            for slot, j in enumerate(ACTIVE_ROT_JOINTS):
                col = 3 + 3 * slot
                if j in held_joint_set:
                    # Hard lock held limb joints at R_prev[j]
                    r_lock = _so3_log(R_prev[j].T @ R_cur[j])
                    H[col : col + 3, col : col + 3] += 1e4 * np.eye(3, dtype=np.float64)
                    g[col : col + 3] += 1e4 * r_lock
                    continue
                if j >= 1 and np.any(prior_w[slot] > 0.0):
                    r_p = _so3_log(R_prior_target[j].T @ R_cur[j])
                    Jr = _so3_inv_right_jacobian(r_p)
                    W = np.diag(prior_w[slot])
                    cost += 0.5 * float(r_p @ (W @ r_p))
                    H[col : col + 3, col : col + 3] += Jr.T @ W @ Jr
                    g[col : col + 3] += Jr.T @ (W @ r_p)
                if vel_scale > 0.0 and vel_w[slot] > 0.0:
                    wv = vel_scale * vel_w[slot]
                    r_v = _so3_log(R_prev[j].T @ R_cur[j])
                    Jr = _so3_inv_right_jacobian(r_v)
                    cost += 0.5 * wv * float(r_v @ r_v)
                    H[col : col + 3, col : col + 3] += wv * (Jr.T @ Jr)
                    g[col : col + 3] += wv * (Jr.T @ r_v)

            H[np.diag_indices(N_DOFS)] += lm_damp
            try:
                dx = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dx = -np.linalg.lstsq(H, g, rcond=None)[0]

            # Step trust-region cap for numerical stability on sudden jumps
            rot_step = dx[3:]
            max_rot = float(np.max(np.abs(rot_step)))
            if max_rot > 0.5:
                dx *= 0.5 / max_rot

            transl_cur = transl_cur + dx[0:3]
            for slot, j in enumerate(ACTIVE_ROT_JOINTS):
                if j in held_joint_set:
                    R_cur[j] = R_prev[j]
                    continue
                col = 3 + 3 * slot
                R_cur[j] = R_cur[j] @ _so3_exp(dx[col : col + 3])
            self._clamp_local_rotations(R_cur)
            final_cost = cost
            if float(np.linalg.norm(dx)) < tol_step:
                break

        return transl_cur, R_cur, final_cost, n_iters

    def step(self, skeleton: Skeleton3D) -> SmplReference:
        """Causal per-frame step: Skeleton3D -> SmplReference."""
        t_wall0 = time.perf_counter()
        t_cap = float(skeleton.t_capture_s)
        if not math.isfinite(t_cap):
            raise ValueError("skeleton.t_capture_s must be finite")
        if self._last_t is not None and t_cap <= self._last_t:
            raise ValueError(f"skeleton.t_capture_s must be strictly increasing ({t_cap} <= {self._last_t})")
        self._last_t = t_cap

        cal_obs = self.calibration.observe(skeleton)
        if cal_obs.recalibrated is not None:
            self._warm_initialized = False
            self._track_start_t = None
            self._prev_held.clear()
            self._blend_start.clear()
        if cal_obs.just_calibrated and self.calibration.result is not None:
            self._on_calibrated(self.calibration.result)

        pts = np.asarray(skeleton.points_m, dtype=np.float64)
        obs = self._observed_mask(skeleton)

        # Still calibrating: emit neutral standing SMPL reference at observed hip heading if available
        if not cal_obs.calibrated or self.calibration.result is None:
            yaw = 0.0
            xy = (0.0, 0.0)
            if all(obs[KP[n]] for n in TRUNK):
                lh, rh = pts[KP["left_hip"]], pts[KP["right_hip"]]
                ls, rs = pts[KP["left_shoulder"]], pts[KP["right_shoulder"]]
                y_p = _unit(lh - rh)
                z_t = _unit(0.5 * (ls + rs) - 0.5 * (lh + rh))
                if y_p is not None and z_t is not None:
                    x_p = _unit(np.cross(y_p, z_t))
                    if x_p is not None:
                        yaw = math.atan2(float(x_p[1]), float(x_p[0]))
                mh = 0.5 * (lh + rh)
                xy = (float(mh[0]), float(mh[1]))
            ref = self.neutral_standing_reference(
                root_xy=xy, yaw_rad=yaw, seq=skeleton.seq, t_capture_s=t_cap,
                status="calibrating", source="smpl_ik",
            )
            self._last_ref = ref
            self.last_diagnostics = SmplStepDiagnostics(
                status="calibrating", calibration_state=cal_obs.state, calibration=cal_obs,
                betas=self.betas.copy(), reasons=cal_obs.reasons,
                total_ms=1e3 * (time.perf_counter() - t_wall0),
            )
            return ref

        # Post-calibration frame check (trunk support + plausibility)
        trunk_ok = all(obs[KP[n]] for n in TRUNK)
        accepted = (cal_obs.frame_accepted or cal_obs.just_calibrated) and trunk_ok
        if not accepted:
            if self._last_ref is not None:
                ref = SmplReference(
                    seq=int(skeleton.seq),
                    t_capture_s=t_cap,
                    t_host_publish_s=math.nan,
                    root_pos_m=self._last_ref.root_pos_m.copy(),
                    root_quat_wxyz=self._last_ref.root_quat_wxyz.copy(),
                    joints_local_m=self._last_ref.joints_local_m.copy(),
                    wrist_q6_rad=self._last_ref.wrist_q6_rad.copy(),
                    status="no_valid_reference",
                    source="smpl_ik",
                )
            else:
                ref = self.neutral_standing_reference(
                    seq=skeleton.seq, t_capture_s=t_cap, status="no_valid_reference", source="smpl_ik",
                )
            self._last_ref = ref
            self.last_diagnostics = SmplStepDiagnostics(
                status="no_valid_reference", calibration_state=cal_obs.state, calibration=cal_obs,
                betas=self.betas.copy(), reasons=cal_obs.reasons if cal_obs.reasons else ("trunk_unobserved",),
                total_ms=1e3 * (time.perf_counter() - t_wall0),
            )
            return ref

        # Pelvis orientation target matching body_frames.json (exact hip-line Y, pelvis pitch = trunk_share * trunk pitch)
        lh, rh = pts[KP["left_hip"]], pts[KP["right_hip"]]
        ls, rs = pts[KP["left_shoulder"]], pts[KP["right_shoulder"]]
        y_p = _unit(lh - rh)
        z_t = _unit(0.5 * (ls + rs) - 0.5 * (lh + rh))
        if y_p is None or z_t is None:
            ref = self.neutral_standing_reference(
                seq=skeleton.seq, t_capture_s=t_cap, status="no_valid_reference", source="smpl_ik",
            )
            self._last_ref = ref
            return ref
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_world = _unit(world_up - float(np.dot(world_up, y_p)) * y_p)
        u_trunk = _unit(z_t - float(np.dot(z_t, y_p)) * y_p)
        if u_world is not None and u_trunk is not None:
            x_world = np.cross(y_p, u_world)
            trunk_pitch = math.atan2(float(np.dot(u_trunk, x_world)), float(np.dot(u_trunk, u_world)))
            pelvis_pitch = self.pelvis_trunk_share * trunk_pitch
            z_p = math.cos(pelvis_pitch) * u_world + math.sin(pelvis_pitch) * x_world
            x_p = np.cross(y_p, z_p)
        else:
            x_p = _unit(np.cross(y_p, z_t))
            if x_p is None:
                x_p = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            z_p = np.cross(x_p, y_p)
        R_pelvis_init = np.column_stack([x_p, y_p, z_p])

        # Determine held limbs (strict >= min_views gate + arm bone-length plausibility)
        held_limbs: set[str] = set()
        for side in ("left", "right"):
            if not (obs[KP[f"{side}_knee"]] and obs[KP[f"{side}_ankle"]]):
                held_limbs.add(f"{side}_leg")
            if not self._arm_ok(side, pts, obs, self.calibration.result):
                held_limbs.add(f"{side}_arm")

        t_solve0 = time.perf_counter()
        transl, R_sol, ik_cost, n_iters = self._solve_ik(pts, obs, R_pelvis_init, held_limbs)
        solve_ms = 1e3 * (time.perf_counter() - t_solve0)

        self._transl_state = transl.copy()
        self._R_state = R_sol.copy()
        self._warm_initialized = True

        # Release blend for limbs transitioning from held -> active
        R_pub = R_sol.copy()
        if self.release_blend_s > 0.0:
            for limb in ("left_leg", "right_leg", "left_arm", "right_arm"):
                if limb in self._prev_held and limb not in held_limbs:
                    snap = {j: self._R_published[j].copy() for j in _LIMB_JOINTS[limb]}
                    self._blend_start[limb] = (t_cap, snap)
                if limb in self._blend_start:
                    t0_b, snap = self._blend_start[limb]
                    alpha = (t_cap - t0_b) / self.release_blend_s
                    if alpha >= 1.0:
                        del self._blend_start[limb]
                    else:
                        a = max(0.0, alpha)
                        for j, R_from in snap.items():
                            d_aa = _so3_log(R_from.T @ R_sol[j])
                            R_pub[j] = R_from @ _so3_exp(a * d_aa)
        self._prev_held = set(held_limbs)

        # Startup blend from neutral standing pose on initial tracking entry
        if self._track_start_t is None:
            self._track_start_t = t_cap
            self._startup_R0 = self._neutral_stand_R.copy()
            # Keep initial heading aligned to operator's current pelvis heading
            q_h = heading_quat_wxyz(quat_wxyz_from_matrix(R_pub[0]))
            self._startup_R0[0] = Rotation.from_quat(q_h[[1, 2, 3, 0]]).as_matrix()
            self._startup_transl0 = np.array([transl[0], transl[1], self._neutral_hip_z], dtype=np.float64)

        transl_pub = transl.copy()
        if self.startup_blend_s > 0.0 and self._startup_R0 is not None and self._startup_transl0 is not None:
            a_st = (t_cap - self._track_start_t) / self.startup_blend_s
            if a_st < 1.0:
                a = max(0.0, a_st)
                transl_pub = (1.0 - a) * self._startup_transl0 + a * transl
                for j in ACTIVE_ROT_JOINTS:
                    d_aa = _so3_log(self._startup_R0[j].T @ R_pub[j])
                    R_pub[j] = self._startup_R0[j] @ _so3_exp(a * d_aa)

        self._R_published = R_pub.copy()
        joints_local = self.body_model.fk_local(R_pub, self._out_offsets)
        q_root = quat_canonical_wxyz(quat_wxyz_from_matrix(R_pub[0]))

        ref = SmplReference(
            seq=int(skeleton.seq),
            t_capture_s=t_cap,
            t_host_publish_s=math.nan,
            root_pos_m=transl_pub,
            root_quat_wxyz=q_root,
            joints_local_m=joints_local,
            wrist_q6_rad=np.zeros(N_SMPL_WRISTS, dtype=np.float64),
            status="tracking",
            source="smpl_ik",
        )
        self._last_ref = ref
        self.last_diagnostics = SmplStepDiagnostics(
            status="tracking",
            held_groups=tuple(sorted(held_limbs)),
            solve_ms=solve_ms,
            total_ms=1e3 * (time.perf_counter() - t_wall0),
            ik_cost=ik_cost,
            iterations=n_iters,
            calibration_state=cal_obs.state,
            calibration=cal_obs,
            betas=self.betas.copy(),
            reasons=(),
        )
        return ref


def blend_smpl_reference(a: SmplReference, b: SmplReference, alpha: float, *, seq: int) -> SmplReference:
    """Linear blend of root_pos / joints_local / wrists and SLERP of root_quat (alpha in [0, 1])."""
    al = float(min(max(alpha, 0.0), 1.0))
    ra = Rotation.from_quat(a.root_quat_wxyz[[1, 2, 3, 0]])
    rb = Rotation.from_quat(b.root_quat_wxyz[[1, 2, 3, 0]])
    q_xyzw = Slerp([0.0, 1.0], Rotation.concatenate([ra, rb]))([al])[0].as_quat()
    q_wxyz = quat_canonical_wxyz(np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))
    return SmplReference(
        seq=int(seq),
        t_capture_s=float(b.t_capture_s),
        t_host_publish_s=math.nan,
        root_pos_m=(1.0 - al) * a.root_pos_m + al * b.root_pos_m,
        root_quat_wxyz=q_wxyz,
        joints_local_m=(1.0 - al) * a.joints_local_m + al * b.joints_local_m,
        wrist_q6_rad=(1.0 - al) * a.wrist_q6_rad + al * b.wrist_q6_rad,
        status="recovering",
        source=b.source,
    )
