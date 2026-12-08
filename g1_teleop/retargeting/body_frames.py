"""Ported from g1_imitation/core/s45c_keypoint_ik.py (git 97c45ce + working tree 2026-11-11). Changes: the frame
constructions that were inline in KeypointIKRetargeter.step (_frame_zx / _frame_xz) became a standalone builder with
the contracts.messages.BodyPose axis conventions (hand frame relabelled: Y = pinky->index MCP on the left hand,
index->pinky on the right, Z = X x Y palmar; S45c had Z = index - pinky); pelvis Gram-Schmidt order is Y-primary by
default (S45c order kept as option "z"); pelvis pitch share applied as an exact rotation about the hip line (equal to
the S45c bisector at share 0.5 for a sagittal lean); explicit degeneracy rules (missing points, short baselines,
near-parallel axes, sole normal below the horizon) returning quat None; quality heuristics; a reason per frame.

Gram-Schmidt human body frames (重构方案 §4.1): Skeleton3D (golden-27 keypoints) -> contracts BodyFrames.

Input     Skeleton3D: points_m (27, 3) world W (metres; right-handed +X forward, +Y left, +Z up, floor z = 0),
          valid (27,), n_views (27,), reproj_px (27,) px. seq and t_capture_s (camera PTP seconds) are copied to the
          output unchanged; the builder is stateless (no time filtering, no memory between frames).
Output    contracts BodyFrames: 6D BodyPose for pelvis, torso, left/right foot, left/right hand (unit quaternion
          [w, x, y, z] of the local frame in W, or None), position-only BodyPose for elbows and knees.
Frames    (Gram-Schmidt: primary axis normalised, secondary orthogonalised against it and normalised, third = cross)
  pelvis  origin mid-hip. Y (primary) = right_hip -> left_hip. Rotation about Y is NOT observable from two hip
          points: free_axis "y", filled by the assumption "pelvis pitch = trunk_share x trunk pitch": with g = world +Z
          and t = mid-hip -> mid-shoulder axis, both projected on the plane normal to Y, trunk pitch phi = signed angle
          from g to t about Y, and Z = g turned about Y by trunk_share x phi; X = Y x Z (forward).
          Option primary_axis "z" (legacy S45c): Z = normalise((1 - s) world_up + s trunk_up), Y = hip line
          orthogonalised against Z (then the assumption also tilts the measured hip line).
  torso   origin mid-shoulder. Z (primary) = mid-hip -> mid-shoulder; Y = right -> left shoulder orthogonalised; X = Y x Z.
  foot    origin ankle. X (primary) = heel -> midpoint(big toe, small toe); lateral L = small - big toe (left foot),
          big - small toe (right foot), i.e. towards +Y for both feet when standing; Z = normalise(X x L) (sole normal,
          up); Y = Z x X.
  hand    origin wrist. X (primary) = wrist -> midpoint(index MCP, pinky MCP) (distal); Y = pinky -> index MCP (left
          hand) / index -> pinky MCP (right hand) orthogonalised against X; Z = X x Y (palmar normal). Anatomical pose
          (arms down, palms forward): X = -Z_W, Y = +Y_W, Z = +X_W for both hands.
  elbows, knees: position only (straight limbs make a 3-point frame singular; 重构方案 §4.1).
Quality   heuristic ranking in [0, 1], NOT a probability (configs/body_frames.json "quality"):
          point q = 0 invalid; unsupported_point_quality (0.1) if valid with n_views < 2 (e.g. a filter hold);
          otherwise min(1, n_views / full_support_views) / (1 + (reproj_px / reproj_half_quality_px)^2).
          position_quality = min q of the origin points; orientation_quality = min q of all defining points x min over
          the frame's axis pairs of clip((angle - min_axis_angle) / (full_quality_axis_angle - min_axis_angle), 0, 1)
          with the angle between the two directions folded to [0, 90] deg.
Failure   quat None + orientation_quality 0 (never a guessed orientation) when a defining point is invalid, a
          baseline is shorter than its configured minimum, two defining directions are within min_axis_angle_deg of
          parallel, or a sole normal is tilted more than max_sole_normal_tilt_deg from +Z; the reason is reported in
          GramSchmidtBodyFrames.last_reasons. Unknown positions are NaN with quality 0. ValueError on malformed input.
Verified  g1_teleop/tests/test_retarget_body_frames.py: anatomical synthetic pose -> documented axes, mirrored skeleton
          (contracts.keypoints.mirror_points_y) -> mirrored frames, degenerate cases -> None, pelvis free axis and
          assumption, quality formula, BodyFrames.validate() on every output.
Runtime   numpy + scipy only (vision Py3.11 and robot Py3.10). Measured 2026-11-11 on a shared CPU: 0.24 ms p50 /
          0.34 ms p99 per frame, i.e. above the < 0.2 ms of 重构方案 §4.1 (Python overhead; not optimised).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from ..config import load_config
from ..contracts.conventions import matrix_from_quat_wxyz, quat_xyzw_to_wxyz
from ..contracts.keypoints import KP, NUM_KEYPOINTS
from ..contracts.messages import BODY_FRAMES_6D, BODY_POINTS_3D, BodyFrames, BodyPose, Skeleton3D

SIDES = ("left", "right")
_Z = np.array([0.0, 0.0, 1.0])

# Keypoints that define each frame: (origin points, all points used by the orientation).
FRAME_POINTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "pelvis": (("left_hip", "right_hip"), ("left_hip", "right_hip", "left_shoulder", "right_shoulder")),
    "torso": (("left_shoulder", "right_shoulder"), ("left_shoulder", "right_shoulder", "left_hip", "right_hip")),
}
for _s in SIDES:
    FRAME_POINTS[f"{_s}_foot"] = ((f"{_s}_ankle",), (f"{_s}_heel", f"{_s}_big_toe", f"{_s}_small_toe"))
    FRAME_POINTS[f"{_s}_hand"] = ((f"{_s}_wrist",), (f"{_s}_wrist", f"{_s}_index_mcp", f"{_s}_pinky_mcp"))
    FRAME_POINTS[f"{_s}_elbow"] = ((f"{_s}_elbow",), ())
    FRAME_POINTS[f"{_s}_knee"] = ((f"{_s}_knee",), ())


def deep_update(base: dict, overrides: dict) -> dict:
    """Copy of `base` with `overrides` merged recursively (dict values merge, everything else replaces)."""
    out = dict(base)
    for k, v in (overrides or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def point_quality(valid: np.ndarray, n_views: np.ndarray, reproj_px: np.ndarray, qcfg: dict) -> np.ndarray:
    """(27,) per-keypoint quality in [0, 1] (formula in the module docstring; a heuristic, not a probability)."""
    v = np.asarray(valid, dtype=bool)
    n = np.asarray(n_views, dtype=np.float64)
    e = np.asarray(reproj_px, dtype=np.float64)
    full = float(qcfg["full_support_views"])
    half = float(qcfg["reproj_half_quality_px"])
    if full < 2.0 or half <= 0.0:
        raise ValueError("quality.full_support_views must be >= 2 and reproj_half_quality_px > 0")
    supported = v & (n >= 2) & np.isfinite(e)
    q = np.zeros(v.shape, dtype=np.float64)
    q[v] = float(qcfg["unsupported_point_quality"])
    q[supported] = np.minimum(1.0, n[supported] / full) / (1.0 + (e[supported] / half) ** 2)
    return q


def folded_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two non-zero directions folded to [0, 90] deg (0 = parallel or anti-parallel)."""
    c = abs(float(np.dot(a, b))) / (float(np.linalg.norm(a)) * float(np.linalg.norm(b)))
    return math.degrees(math.acos(min(1.0, c)))


class GramSchmidtBodyFrames:
    """BodyFrameBuilder (retargeting/interfaces.py): build(skeleton) -> BodyFrames. Stateless apart from last_reasons."""

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = cfg if cfg is not None else load_config("body_frames")
        c = self.cfg
        self.share = float(c["pelvis"]["trunk_share"])
        if not 0.0 <= self.share <= 1.0:
            raise ValueError("pelvis.trunk_share must be in [0, 1]")
        self.primary = str(c["pelvis"].get("primary_axis", "y"))
        if self.primary not in ("y", "z"):
            raise ValueError("pelvis.primary_axis must be 'y' or 'z'")
        self.min_angle = float(c["min_axis_angle_deg"])
        self.full_angle = float(c["quality"]["full_quality_axis_angle_deg"])
        if not 0.0 < self.min_angle < self.full_angle <= 90.0:
            raise ValueError("need 0 < min_axis_angle_deg < full_quality_axis_angle_deg <= 90")
        self.max_sole_tilt = float(c["foot"]["max_sole_normal_tilt_deg"])
        if self.primary == "y":
            self.pelvis_assumption = (f"pelvis pitch about the hip line = {self.share:g} x trunk pitch (mid-hip -> "
                                      "mid-shoulder axis vs gravity, both projected normal to the hip line)")
        else:
            self.pelvis_assumption = (f"legacy S45c: pelvis +Z = normalise({1.0 - self.share:g} world_up + "
                                      f"{self.share:g} trunk_up), hip line orthogonalised against it")
        self.last_reasons: dict[str, str] = {}

    # ---- helpers ----------------------------------------------------------------------------------------------------
    def _geometry_term(self, angle_deg: float) -> float:
        return float(np.clip((angle_deg - self.min_angle) / (self.full_angle - self.min_angle), 0.0, 1.0))

    @staticmethod
    def _q(qual: np.ndarray, names) -> float:
        return float(min(qual[KP[n]] for n in names)) if names else 1.0

    # ---- frames (each returns (R or None, geometry term, reason)) ------------------------------------------------
    def _pelvis(self, p):
        c = self.cfg["pelvis"]
        lh, rh, ls, rs = (p[KP[n]] for n in ("left_hip", "right_hip", "left_shoulder", "right_shoulder"))
        hip = lh - rh
        trunk = 0.5 * (ls + rs) - 0.5 * (lh + rh)
        if float(np.linalg.norm(hip)) < float(c["min_hip_width_m"]):
            return None, 0.0, "hip_width_too_short"
        if float(np.linalg.norm(trunk)) < float(c["min_trunk_length_m"]):
            return None, 0.0, "trunk_too_short"
        a_vert = folded_angle_deg(hip, _Z)
        a_trunk = folded_angle_deg(hip, trunk)
        if a_vert < self.min_angle:
            return None, 0.0, "hip_line_near_vertical"
        if a_trunk < self.min_angle:
            return None, 0.0, "hip_line_near_trunk_axis"
        t = trunk / np.linalg.norm(trunk)
        if self.primary == "y":
            y = hip / np.linalg.norm(hip)
            g = _Z - np.dot(_Z, y) * y
            g /= np.linalg.norm(g)
            tp = t - np.dot(t, y) * y
            tp /= np.linalg.norm(tp)
            phi = math.atan2(float(np.dot(np.cross(g, tp), y)), float(np.dot(g, tp)))
            a = self.share * phi
            z = math.cos(a) * g + math.sin(a) * np.cross(y, g)
            z /= np.linalg.norm(z)
        else:                                                    # legacy S45c: _frame_zx(blend, hip line)
            z = (1.0 - self.share) * _Z + self.share * t
            nz = float(np.linalg.norm(z))
            if nz < 1e-6:
                return None, 0.0, "trunk_points_down"
            z /= nz
            y = hip - np.dot(hip, z) * z
            ny = float(np.linalg.norm(y))
            if ny < 1e-6:
                return None, 0.0, "hip_line_near_vertical"
            y /= ny
        x = np.cross(y, z)
        return np.column_stack([x, y, z]), min(self._geometry_term(a_vert), self._geometry_term(a_trunk)), ""

    def _torso(self, p):
        c = self.cfg["torso"]
        lh, rh, ls, rs = (p[KP[n]] for n in ("left_hip", "right_hip", "left_shoulder", "right_shoulder"))
        trunk = 0.5 * (ls + rs) - 0.5 * (lh + rh)
        sh = ls - rs
        if float(np.linalg.norm(sh)) < float(c["min_shoulder_width_m"]):
            return None, 0.0, "shoulder_width_too_short"
        if float(np.linalg.norm(trunk)) < float(c["min_trunk_length_m"]):
            return None, 0.0, "trunk_too_short"
        ang = folded_angle_deg(sh, trunk)
        if ang < self.min_angle:
            return None, 0.0, "shoulder_line_near_trunk_axis"
        z = trunk / np.linalg.norm(trunk)
        y = sh - np.dot(sh, z) * z
        y /= np.linalg.norm(y)
        return np.column_stack([np.cross(y, z), y, z]), self._geometry_term(ang), ""

    def _foot(self, p, side):
        c = self.cfg["foot"]
        heel, big, small = (p[KP[f"{side}_{n}"]] for n in ("heel", "big_toe", "small_toe"))
        fwd = 0.5 * (big + small) - heel
        lat = (small - big) if side == "left" else (big - small)
        if float(np.linalg.norm(fwd)) < float(c["min_heel_to_toe_m"]):
            return None, 0.0, "heel_to_toe_too_short"
        if float(np.linalg.norm(lat)) < float(c["min_toe_spread_m"]):
            return None, 0.0, "toe_spread_too_short"
        ang = folded_angle_deg(fwd, lat)
        if ang < self.min_angle:
            return None, 0.0, "toe_line_near_foot_axis"
        x = fwd / np.linalg.norm(fwd)
        z = np.cross(x, lat)
        z /= np.linalg.norm(z)
        if math.degrees(math.acos(float(np.clip(z[2], -1.0, 1.0)))) > self.max_sole_tilt:
            return None, 0.0, "sole_normal_below_limit"
        return np.column_stack([x, np.cross(z, x), z]), self._geometry_term(ang), ""

    def _hand(self, p, side):
        c = self.cfg["hand"]
        w, ii, pp = (p[KP[f"{side}_{n}"]] for n in ("wrist", "index_mcp", "pinky_mcp"))
        fwd = 0.5 * (ii + pp) - w
        lat = (ii - pp) if side == "left" else (pp - ii)
        if float(np.linalg.norm(fwd)) < float(c["min_wrist_to_mcp_m"]):
            return None, 0.0, "wrist_to_mcp_too_short"
        if float(np.linalg.norm(lat)) < float(c["min_mcp_spread_m"]):
            return None, 0.0, "mcp_spread_too_short"
        ang = folded_angle_deg(fwd, lat)
        if ang < self.min_angle:
            return None, 0.0, "mcp_line_near_hand_axis"
        x = fwd / np.linalg.norm(fwd)
        y = lat - np.dot(lat, x) * x
        y /= np.linalg.norm(y)
        return np.column_stack([x, y, np.cross(x, y)]), self._geometry_term(ang), ""

    # ---- public API -------------------------------------------------------------------------------------------------
    def build(self, skeleton: Skeleton3D) -> BodyFrames:
        frames, reasons = self.build_with_reasons(skeleton)
        self.last_reasons = reasons
        return frames

    def build_with_reasons(self, skeleton: Skeleton3D) -> tuple[BodyFrames, dict[str, str]]:
        p = np.asarray(skeleton.points_m, dtype=np.float64)
        if p.shape != (NUM_KEYPOINTS, 3):
            raise ValueError(f"points_m must be ({NUM_KEYPOINTS}, 3), got {p.shape}")
        valid = np.asarray(skeleton.valid, dtype=bool) & np.all(np.isfinite(p), axis=1)
        qual = point_quality(valid, skeleton.n_views, skeleton.reproj_px, self.cfg["quality"])
        ok = lambda names: all(valid[KP[n]] for n in names)              # noqa: E731

        rotations: dict[str, np.ndarray] = {}
        geom: dict[str, float] = {}
        reasons: dict[str, str] = {}
        builders = {"pelvis": lambda: self._pelvis(p), "torso": lambda: self._torso(p)}
        for s in SIDES:
            builders[f"{s}_foot"] = (lambda side=s: self._foot(p, side))
            builders[f"{s}_hand"] = (lambda side=s: self._hand(p, side))
        for name in BODY_FRAMES_6D:
            if not ok(FRAME_POINTS[name][1]):
                reasons[name] = "missing_points"
                continue
            R, g, why = builders[name]()
            if R is None or g <= 0.0:
                reasons[name] = why or "degenerate_geometry"
                continue
            rotations[name] = R
            geom[name] = g
        quats: dict[str, np.ndarray] = {}
        if rotations:
            names = list(rotations)
            xyzw = Rotation.from_matrix(np.stack([rotations[n] for n in names])).as_quat()
            for n, q in zip(names, quat_xyzw_to_wxyz(xyzw)):
                quats[n] = q / np.linalg.norm(q)

        poses: dict[str, BodyPose] = {}
        for name in BODY_FRAMES_6D + BODY_POINTS_3D:
            origin, orient = FRAME_POINTS[name]
            if ok(origin):
                pos = np.mean([p[KP[n]] for n in origin], axis=0)
                pos_q = self._q(qual, origin)
            else:
                pos = np.full(3, np.nan)
                pos_q = 0.0
                reasons.setdefault(name, "origin_missing")
            if name in quats:
                o_q = self._q(qual, orient) * geom[name]
                free = "y" if name == "pelvis" else None
                poses[name] = BodyPose(pos, quats[name], pos_q, o_q, free_axis=free,
                                       assumption=self.pelvis_assumption if free else None)
            else:
                poses[name] = BodyPose(pos, None, pos_q, 0.0)
        return BodyFrames(seq=int(skeleton.seq), t_capture_s=float(skeleton.t_capture_s), poses=poses), reasons


def rotation_matrix(pose: BodyPose) -> np.ndarray | None:
    """3x3 rotation of a BodyPose (columns = local axes in W), or None if its orientation is unknown."""
    if pose.quat_wxyz is None:
        return None
    return matrix_from_quat_wxyz(pose.quat_wxyz)
