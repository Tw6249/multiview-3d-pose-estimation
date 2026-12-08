"""Compact reference (route 4B, RESERVED; 重构方案 §4.3): BodyFrames -> pelvis height / velocities + wrist and ankle
SE(3) relative to the pelvis. Extraction only: there is NO policy that consumes it in g1_teleop.

Facts (checked 2026-11-11, see g1_teleop/README.md): HuMiT ("Low-Latency Whole-Body Humanoid Teleoperation via Compact
Reference Tracking", arXiv 2610.29903) released training code only (no weights, no deployment code) and expects 6-DoF
wrists and ankles from VR trackers. Here wrist orientation comes from the MCP-derived hand frame and ankle orientation
from the heel / toe sole frame (both unverified against ground truth; the old S45c stopped tracking the MCP hand frame
because it flipped by ~180 deg). AGENTS.md requires gait to come from the source legs and pelvis; a compact-reference
policy would replace the leg joint reference by end-effector targets, so this is a research option, not a replacement
of the keypoint IK / GMR routes.

Input    contracts BodyFrames (world W metres, +X fwd / +Y left / +Z up, floor z = 0; quaternions [w, x, y, z]),
         one per call with strictly increasing t_capture_s (camera PTP seconds).
         scale: closed-form operator -> robot length ratio (OperatorCalibrationResult.scale); floor_offset_m: the
         calibrated standing floor offset (0 if unknown).
Output   CompactReference:
           pelvis_height_m          scale x (pelvis z - floor_offset_m); NaN if the pelvis position is unknown.
           pelvis_lin_vel_w_m_s     (3,) scale x backward difference of the pelvis position, world frame.
           pelvis_ang_vel_body_rad_s (3,) rotvec(R_prev^T R) / dt, pelvis frame. Includes the pelvis pitch ASSUMPTION
                                    of body_frames (free axis y); NaN unless both frames know the orientation.
           links: left_hand, right_hand (wrists), left_foot, right_foot (ankles) -> RelativePose:
                    position_pelvis_m (3,) = scale x R_pelvis^T (p_link - p_pelvis), NaN if unknown;
                    quat_pelvis_wxyz = q_pelvis^-1 * q_link, or None if either orientation is unknown.
         Velocities are NaN (unknown, never 0) on the first frame and after any frame without the needed data.
Failure  ValueError on non-increasing time, non-positive scale or a malformed BodyFrames (validate()).
Verified g1_teleop/tests/test_retarget_compact_reference.py (identity / translated / rotated synthetic frames, unknowns
         stay NaN / None, velocities by finite differences, mirrored input).
Runtime  numpy + scipy only (vision Py3.11 and robot Py3.10).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..contracts.conventions import quat_normalize_wxyz, quat_wxyz_from_rotation, rotation_from_quat_wxyz
from ..contracts.messages import BodyFrames

COMPACT_LINKS = ("left_hand", "right_hand", "left_foot", "right_foot")


@dataclass
class RelativePose:
    position_pelvis_m: np.ndarray            # (3,) NaN if unknown
    quat_pelvis_wxyz: np.ndarray | None      # unit [w, x, y, z] or None


@dataclass
class CompactReference:
    seq: int
    t_capture_s: float
    scale: float
    pelvis_height_m: float
    pelvis_lin_vel_w_m_s: np.ndarray
    pelvis_ang_vel_body_rad_s: np.ndarray
    links: dict[str, RelativePose] = field(default_factory=dict)

    def validate(self) -> None:
        if not (math.isfinite(self.t_capture_s) and self.scale > 0.0):
            raise ValueError("t_capture_s must be finite and scale positive")
        for name, shape in (("pelvis_lin_vel_w_m_s", (3,)), ("pelvis_ang_vel_body_rad_s", (3,))):
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if set(self.links) != set(COMPACT_LINKS):
            raise ValueError(f"links must be {COMPACT_LINKS}")
        for name, rp in self.links.items():
            p = np.asarray(rp.position_pelvis_m)
            if p.shape != (3,) or (np.any(np.isfinite(p)) and not np.all(np.isfinite(p))):
                raise ValueError(f"{name}: position must be (3,) and all-finite or all-NaN")
            if rp.quat_pelvis_wxyz is not None:
                q = np.asarray(rp.quat_pelvis_wxyz, dtype=np.float64)
                if q.shape != (4,) or abs(float(np.linalg.norm(q)) - 1.0) > 1e-6:
                    raise ValueError(f"{name}: quaternion must be a unit [w, x, y, z]")


class CompactReferenceExtractor:
    def __init__(self, scale: float = 1.0, floor_offset_m: float = 0.0) -> None:
        if not scale > 0.0 or not math.isfinite(float(floor_offset_m)):
            raise ValueError("scale must be positive and floor_offset_m finite")
        self.scale = float(scale)
        self.floor_offset_m = float(floor_offset_m)
        self.reset()

    def reset(self) -> None:
        self._prev: tuple[float, np.ndarray, np.ndarray | None] | None = None
        self._t_last: float | None = None

    def step(self, frames: BodyFrames) -> CompactReference:
        frames.validate()
        t = float(frames.t_capture_s)
        if self._t_last is not None and not t > self._t_last:
            raise ValueError("t_capture_s must be strictly increasing")
        self._t_last = t
        pel = frames.poses["pelvis"]
        p_pel = np.asarray(pel.position_m, dtype=np.float64)
        pos_known = bool(np.all(np.isfinite(p_pel)))
        q_pel = None if pel.quat_wxyz is None else quat_normalize_wxyz(pel.quat_wxyz)
        R_pel = None if q_pel is None else rotation_from_quat_wxyz(q_pel)
        lin = np.full(3, np.nan)
        ang = np.full(3, np.nan)
        if self._prev is not None and pos_known:
            t0, p0, r0 = self._prev
            dt = t - t0
            if np.all(np.isfinite(p0)):
                lin = self.scale * (p_pel - p0) / dt
            if r0 is not None and R_pel is not None:
                ang = (r0.inv() * R_pel).as_rotvec() / dt
        self._prev = (t, p_pel.copy(), R_pel) if pos_known else None
        links = {}
        for name in COMPACT_LINKS:
            pose = frames.poses[name]
            p = np.asarray(pose.position_m, dtype=np.float64)
            if R_pel is not None and pos_known and np.all(np.isfinite(p)):
                rel_p = self.scale * R_pel.inv().apply(p - p_pel)
            else:
                rel_p = np.full(3, np.nan)
            rel_q = None
            if R_pel is not None and pose.quat_wxyz is not None:
                rel_q = quat_wxyz_from_rotation(R_pel.inv() * rotation_from_quat_wxyz(pose.quat_wxyz))
            links[name] = RelativePose(rel_p, rel_q)
        height = self.scale * (float(p_pel[2]) - self.floor_offset_m) if pos_known else math.nan
        out = CompactReference(seq=int(frames.seq), t_capture_s=t, scale=self.scale, pelvis_height_m=height,
                               pelvis_lin_vel_w_m_s=lin, pelvis_ang_vel_body_rad_s=ang, links=links)
        out.validate()
        return out
