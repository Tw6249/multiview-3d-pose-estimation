"""Ported from g1_imitation/core/realtime_reference_gate.py::HumanFrameGate (calibration samples = standing check,
frozen medians, implausible-height restart, post-calibration checks, lost-too-long recalibration) and the calibration
part of g1_imitation/core/s45c_keypoint_ik.py::KeypointIKRetargeter.step (median leg bones over calibration_s ->
scale) (git 97c45ce + working tree 2026-11-11). Changes: the gate and the IK calibration (two objects with two clocks
in the old live stream) are one explicit state machine; medians cover arm segments too (used by the arm gate, which
had its own copy); the standing floor offset is new (重构方案 §4.2.2); Skeleton3D n_views / reproj_px replace the S2
inlier / reprojection arrays (a point held by the filter has n_views 0 and fails the support check as before).

Operator calibration (重构方案 §4.2.2) and calibrated-body frame plausibility for the retargeter.

Input    one Skeleton3D per call (world W metres, floor z = 0; t_capture_s camera PTP seconds, strictly increasing).
Output   CalibrationObservation per call (state, reasons, flags) and, once calibrated, OperatorCalibrationResult:
         segment medians (m), standing mid-hip height (m), floor offset (m), human / robot leg length (m) and
         scale = robot leg length / human leg length (root-displacement scale of the keypoint IK).
States   "waiting"    no standing sample yet (or restarted).
         "collecting" standing samples are being collected; complete on a sample frame once calibration_s has elapsed
                      since the first sample and >= min_calibration_samples exist. A sample arriving more than
                      max_sample_gap_s after the previous one starts a new collection (g1_teleop: the old IK timed the
                      window from the first sample only, so the 2026-11-11 passthrough run calibrated on 3 samples
                      taken 69 s apart, frames 16158 / 18224 / 18225). Then the medians are validated
                      (standing hip height range, |floor offset|): pass -> "calibrated", fail -> restart (reason
                      recorded, the frame becomes the first sample of the new collection if it is one).
         "calibrated" the result is frozen. Each frame is checked against it (frame_accepted); no accepted frame for
                      recalibrate_after_lost_s -> restart ("lost_too_long": the person may have left or changed) and
                      the frame is processed as a calibration frame.
Observed point: valid and supported by >= min_point_views views (default min_trunk_views; NEW 2026-11-12). Points
         with fewer views are unobserved for every measurement below.
Standing sample (all required): trunk + leg points observed; every hip / shoulder supported by >= min_trunk_views views
         with finite reprojection <= max_trunk_reprojection_px; both ankles <= max_standing_ankle_z_m; mid-hip height /
         mean leg length (thigh + shank) in standing_hip_to_leg_ratio_range; left / right leg ratio in
         leg_symmetry_ratio_range. Stillness is NOT checked (as in the old gate; medians absorb small motion).
Plausibility (calibrated): trunk valid and supported; every present trunk / leg segment within [length_ratio_min,
         length_ratio_max] x its median; mid-hip height within hip_height_ratio_range x standing height; lowest present
         ankle / heel <= max_lowest_foot_z_m; mid-hip speed since the last ACCEPTED frame below the horizontal /
         vertical limits (skipped when that frame is older than speed_check_max_gap_s).
Segment refinement (cfg "segment_refinement", NEW 2026-11-19, OFF by default): while calibrated, every ACCEPTED frame
         adds the lengths of the listed segments whose two end points are observed (>= min_point_views views) to a
         bounded buffer (max_samples newest values, seeded with the standing samples); the result's median and sample
         count of those segments are replaced by the buffer's. Only arm segments may be listed: they feed the arm gate
         alone, whereas trunk / leg medians define the scale and the plausibility checks and stay frozen. Why: on the
         2026-11-18 live sessions the standing window (arms hanging beside the trunk) gave a forearm fewer than 3
         samples in 7 of 10 / 6 of 16 calibrations (live_20261118_045209 / _035713), the arm gate then reported "fore_uncalibrated" and froze that arm
         until the next recalibration (up to 104 s), and the forearm median of one operator ranged 0.10-0.26 m.
         The samples are NOT filtered by the arm gate (a wrong median would otherwise lock itself in); the median
         tolerates < 50 % wrong lengths. Replay evidence only.
Failure  ValueError on malformed input or non-increasing time. Thresholds are engineering choices copied from the old
         live configuration (configs/retarget_keypoint_ik.json), not validated human statistics. No input is modified.
Verified g1_teleop/tests/test_retarget_operator_calibration.py (standing detection, medians, scale, floor offset, state
         transitions, implausible restart, recalibration after loss, plausibility rejections).
Runtime  numpy only (vision Py3.11 and robot Py3.10).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import math

import numpy as np

from ..contracts.keypoints import KP, LEGS, NUM_KEYPOINTS, TRUNK
from ..contracts.messages import Skeleton3D

CALIBRATION_STATES = ("waiting", "collecting", "calibrated")
SEGMENTS: dict[str, tuple[str, str]] = {
    "hip_width": ("left_hip", "right_hip"),
    "shoulder_width": ("left_shoulder", "right_shoulder"),
    "left_thigh": ("left_hip", "left_knee"),
    "right_thigh": ("right_hip", "right_knee"),
    "left_shank": ("left_knee", "left_ankle"),
    "right_shank": ("right_knee", "right_ankle"),
    "left_upper_arm": ("left_shoulder", "left_elbow"),
    "right_upper_arm": ("right_shoulder", "right_elbow"),
    "left_forearm": ("left_elbow", "left_wrist"),
    "right_forearm": ("right_elbow", "right_wrist"),
}
PLAUSIBILITY_SEGMENTS = ("hip_width", "shoulder_width", "left_thigh", "right_thigh", "left_shank", "right_shank",
                         "torso")
REFINABLE_SEGMENTS = ("left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm")
SOLE_POINTS = ("left_heel", "left_big_toe", "left_small_toe", "right_heel", "right_big_toe", "right_small_toe")
FOOT_FLOOR_POINTS = ("left_ankle", "right_ankle", "left_heel", "right_heel")


@dataclass(frozen=True)
class OperatorCalibrationResult:
    t_start_s: float
    t_end_s: float
    n_samples: int
    segment_lengths_m: dict[str, float]      # medians; key absent if the segment was never measured
    segment_sample_counts: dict[str, int]
    standing_hip_height_m: float
    torso_length_m: float
    floor_offset_m: float                    # NaN if no sole point was ever seen
    human_leg_length_m: float
    robot_leg_length_m: float

    @property
    def scale(self) -> float:
        return self.robot_leg_length_m / self.human_leg_length_m


@dataclass
class CalibrationObservation:
    state: str                                # state after this frame
    calibrated: bool                          # a frozen result exists (may be from this very frame)
    just_calibrated: bool = False             # the calibration completed on this frame
    sample_accepted: bool = False             # this frame was used as a calibration sample
    frame_accepted: bool = False              # calibrated before this frame and the frame passed the checks
    reasons: tuple[str, ...] = ()
    recalibrated: str | None = None           # reason if the calibration restarted on this frame
    diagnostics: dict = field(default_factory=dict)


def _measure(p: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    m: dict[str, float] = {}
    for name, (a, b) in SEGMENTS.items():
        if valid[KP[a]] and valid[KP[b]]:
            m[name] = float(np.linalg.norm(p[KP[b]] - p[KP[a]]))
    if all(valid[KP[n]] for n in TRUNK):
        m["hip_height"] = float(0.5 * (p[KP["left_hip"], 2] + p[KP["right_hip"], 2]))
        mid_hip = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
        mid_sh = 0.5 * (p[KP["left_shoulder"]] + p[KP["right_shoulder"]])
        m["torso"] = float(np.linalg.norm(mid_sh - mid_hip))
    soles = [p[KP[n], 2] for n in SOLE_POINTS if valid[KP[n]]]
    if soles:
        m["lowest_sole_z"] = float(min(soles))
    return m


class OperatorCalibration:
    def __init__(self, cfg: dict, plausibility_cfg: dict | None, robot_leg_length_m: float) -> None:
        self.cfg = cfg
        self.pcfg = plausibility_cfg if plausibility_cfg is not None else {"enabled": False}
        if int(cfg["min_calibration_samples"]) < 3:
            raise ValueError("at least three calibration samples required")
        if not float(cfg["calibration_s"]) >= 0.0:
            raise ValueError("calibration_s must be >= 0")
        if not float(cfg["max_sample_gap_s"]) > 0.0:
            raise ValueError("max_sample_gap_s must be positive")
        if self.pcfg.get("enabled", False):
            if not 0.0 < float(self.pcfg["length_ratio_min"]) < 1.0 < float(self.pcfg["length_ratio_max"]):
                raise ValueError("length ratio interval must contain one")
        if not robot_leg_length_m > 0.0:
            raise ValueError("robot leg length must be positive")
        self.robot_leg_length_m = float(robot_leg_length_m)
        rf = cfg.get("segment_refinement") or {}
        self.refine_segments: tuple[str, ...] = ()
        self.refine_max_samples = 0
        if bool(rf.get("enabled", False)):
            self.refine_segments = tuple(str(s) for s in rf["segments"])
            self.refine_max_samples = int(rf["max_samples"])
            bad = [s for s in self.refine_segments if s not in REFINABLE_SEGMENTS]
            if bad or not self.refine_segments:
                raise ValueError(f"segment_refinement.segments must be a non-empty subset of {REFINABLE_SEGMENTS}, "
                                 f"got {bad or '[]'}")
            if self.refine_max_samples < int(cfg["min_calibration_samples"]):
                raise ValueError("segment_refinement.max_samples must be >= min_calibration_samples")
        self.reset()

    # ---- state ---------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.state = "waiting"
        self.result: OperatorCalibrationResult | None = None
        self._samples: list[dict[str, float]] = []
        self._t_first: float | None = None
        self._t_last: float | None = None
        self._t_last_sample: float | None = None
        self._t_calibrated: float | None = None
        self._last_accepted: tuple[float, np.ndarray] | None = None
        self._refine_buf: dict[str, deque] = {}
        self.n_restarts = 0
        self.n_gap_restarts = 0
        self.last_restart_reason: str | None = None

    def _restart(self, reason: str) -> None:
        self.state = "waiting"
        self.result = None
        self._refine_buf = {}
        self._samples = []
        self._t_first = None
        self._t_last_sample = None
        self._t_calibrated = None
        self._last_accepted = None
        self.n_restarts += 1
        self.last_restart_reason = reason

    # ---- checks ----------------------------------------------------------------------------------------------------
    def _support_reasons(self, sk: Skeleton3D, *, bridged_trunk_indices: tuple[int, ...] = ()) -> list[str]:
        idx = [KP[n] for n in TRUNK]
        counts = np.asarray(sk.n_views)[idx]
        err = np.asarray(sk.reproj_px, dtype=np.float64)[idx]
        min_v = int(self.cfg["min_trunk_views"])
        reasons = []
        if bridged_trunk_indices:
            bridged = set(bridged_trunk_indices)
            req = np.array([2 if kp_i in bridged else min_v for kp_i in idx], dtype=counts.dtype)
            if np.any(counts < req):
                reasons.append("trunk_few_views")
        elif np.any(counts < min_v):
            reasons.append("trunk_few_views")
        if not np.all(np.isfinite(err)) or np.any(err > float(self.cfg["max_trunk_reprojection_px"])):
            reasons.append("trunk_reprojection_outlier")
        return reasons

    def _observed(self, sk: Skeleton3D, p: np.ndarray) -> np.ndarray:
        """valid, finite and supported by >= min_point_views views (module docstring)."""
        n_min = int(self.cfg.get("min_point_views", self.cfg["min_trunk_views"]))
        return np.asarray(sk.valid, dtype=bool) & np.all(np.isfinite(p), axis=1) & (np.asarray(sk.n_views) >= n_min)

    def standing_reasons(self, sk: Skeleton3D) -> tuple[list[str], dict[str, float]]:
        """Reasons why the frame is NOT a standing calibration sample ([] = it is one) and its measurements."""
        p = np.asarray(sk.points_m, dtype=np.float64)
        raw = np.asarray(sk.valid, dtype=bool) & np.all(np.isfinite(p), axis=1)
        if not all(raw[KP[n]] for n in TRUNK + LEGS):
            return ["body_incomplete"], {}
        reasons = self._support_reasons(sk)
        valid = self._observed(sk, p)
        if not all(valid[KP[n]] for n in TRUNK + LEGS):        # a 2-view point never enters the body-size medians
            return reasons + (["legs_few_views"] if not all(valid[KP[n]] for n in LEGS) else []), {}
        m = _measure(p, valid)
        if max(p[KP["left_ankle"], 2], p[KP["right_ankle"], 2]) > float(self.cfg["max_standing_ankle_z_m"]):
            reasons.append("ankles_not_on_floor")
        legs = [m[f"{s}_thigh"] + m[f"{s}_shank"] for s in ("left", "right")]
        if min(legs) <= 0.0:
            return reasons + ["legs_missing"], m
        lo, hi = self.cfg["standing_hip_to_leg_ratio_range"]
        if not float(lo) <= m["hip_height"] / float(np.mean(legs)) <= float(hi):
            reasons.append("hip_height_vs_leg_length")
        lo, hi = self.cfg["leg_symmetry_ratio_range"]
        if not float(lo) <= legs[0] / legs[1] <= float(hi):
            reasons.append("leg_asymmetry")
        max_xy = self.cfg.get("calibration_max_xy_radius_m")
        if max_xy is not None:
            mid_hip = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
            if math.hypot(float(mid_hip[0]), float(mid_hip[1])) > float(max_xy):
                reasons.append("calibration_outside_workspace")
        for cfg_key, seg_key, rsn in (
            ("standing_shoulder_width_m_range", "shoulder_width", "shoulder_width_implausible"),
            ("standing_torso_length_m_range", "torso", "torso_length_implausible"),
            ("standing_hip_width_m_range", "hip_width", "hip_width_implausible"),
        ):
            rng = self.cfg.get(cfg_key)
            if rng is not None and m.get(seg_key, 0.0) > 2.0 * float(rng[1]):
                reasons.append(rsn)
        return reasons, m

    def _finalize(self, t_s: float) -> tuple[OperatorCalibrationResult | None, str | None]:
        keys = sorted({k for s in self._samples for k in s})
        med = {k: float(np.median([s[k] for s in self._samples if k in s])) for k in keys}
        counts = {k: int(sum(k in s for s in self._samples)) for k in keys}
        lo_h, hi_h = self.cfg["standing_hip_height_m_range"]
        if not float(lo_h) <= med["hip_height"] <= float(hi_h):
            return None, "calibration_implausible_hip_height"
        for cfg_key, seg_key, rsn in (
            ("standing_shoulder_width_m_range", "shoulder_width", "calibration_implausible_shoulder_width"),
            ("standing_torso_length_m_range", "torso", "calibration_implausible_torso_length"),
            ("standing_hip_width_m_range", "hip_width", "calibration_implausible_hip_width"),
        ):
            rng = self.cfg.get(cfg_key)
            if rng is not None and seg_key in med:
                if not float(rng[0]) <= med[seg_key] <= float(rng[1]):
                    return None, rsn
        floor = med.get("lowest_sole_z", math.nan)
        if math.isfinite(floor) and abs(floor) > float(self.cfg["max_abs_floor_offset_m"]):
            return None, "calibration_implausible_floor_offset"
        # S45c: scale = robot leg / (0.5 * (median l_thigh + l_shank + r_thigh + r_shank))
        human_leg = 0.5 * (med["left_thigh"] + med["left_shank"] + med["right_thigh"] + med["right_shank"])
        segs = {k: v for k, v in med.items() if k in SEGMENTS}
        return OperatorCalibrationResult(
            t_start_s=float(self._t_first), t_end_s=float(t_s), n_samples=len(self._samples),
            segment_lengths_m=segs, segment_sample_counts={k: counts[k] for k in segs},
            standing_hip_height_m=med["hip_height"], torso_length_m=med["torso"], floor_offset_m=float(floor),
            human_leg_length_m=float(human_leg), robot_leg_length_m=self.robot_leg_length_m), None

    def _seed_refinement(self) -> None:
        """Start the refinement buffers from the standing samples of the calibration that just completed."""
        self._refine_buf = {name: deque((s[name] for s in self._samples if name in s), maxlen=self.refine_max_samples)
                            for name in self.refine_segments}

    def _refine(self, sk: Skeleton3D) -> None:
        """Add this accepted frame's observed lengths of the refined segments; update the result's medians / counts."""
        p = np.asarray(sk.points_m, dtype=np.float64)
        valid = self._observed(sk, p)
        changed = False
        for name in self.refine_segments:
            a, b = SEGMENTS[name]
            if valid[KP[a]] and valid[KP[b]]:
                length = float(np.linalg.norm(p[KP[b]] - p[KP[a]]))
                if math.isfinite(length) and length > 1e-6:
                    self._refine_buf[name].append(length)
                    changed = True
        if not changed:
            return
        lengths = dict(self.result.segment_lengths_m)
        counts = dict(self.result.segment_sample_counts)
        for name, buf in self._refine_buf.items():
            if buf:
                lengths[name] = float(np.median(buf))
                counts[name] = len(buf)
        self.result = replace(self.result, segment_lengths_m=lengths, segment_sample_counts=counts)

    def _plausibility_reasons(
        self, sk: Skeleton3D, t_s: float, *, bridged_trunk_indices: tuple[int, ...] = (),
    ) -> tuple[list[str], dict, np.ndarray | None]:
        p = np.asarray(sk.points_m, dtype=np.float64)
        raw = np.asarray(sk.valid, dtype=bool) & np.all(np.isfinite(p), axis=1)
        if not all(raw[KP[n]] for n in TRUNK):
            return ["trunk_missing"], {}, None
        reasons = self._support_reasons(sk, bridged_trunk_indices=bridged_trunk_indices)
        valid = self._observed(sk, p)                          # length / foot checks on observed points only
        if bridged_trunk_indices:
            valid = valid.copy()
            for kp_i in bridged_trunk_indices:
                if raw[kp_i] and int(np.asarray(sk.n_views)[kp_i]) >= 2:
                    valid[kp_i] = True
        mid_hip = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
        diag: dict = {}
        if not self.pcfg.get("enabled", False) or reasons:      # unsupported trunk: rejected, nothing to measure
            return reasons, diag, mid_hip
        res = self.result
        m = _measure(p, valid)
        ref = dict(res.segment_lengths_m)
        ref["torso"] = res.torso_length_m
        lo, hi = float(self.pcfg["length_ratio_min"]), float(self.pcfg["length_ratio_max"])
        for name in PLAUSIBILITY_SEGMENTS:
            if name in m and name in ref:
                ratio = m[name] / max(ref[name], 1e-6)
                diag[f"{name}_ratio"] = ratio
                if not lo <= ratio <= hi:
                    reasons.append(f"{name}_length_outlier")
        if "hip_height" in m:                                  # trunk observed (min_point_views may exceed min_trunk_views)
            h_ratio = m["hip_height"] / max(res.standing_hip_height_m, 1e-6)
            diag["hip_height_ratio"] = h_ratio
            h_lo, h_hi = self.pcfg["hip_height_ratio_range"]
            if not float(h_lo) <= h_ratio <= float(h_hi):
                reasons.append("hip_height_outlier")
        else:
            reasons.append("trunk_few_point_views")
        feet_z = [p[KP[n], 2] for n in FOOT_FLOOR_POINTS if valid[KP[n]]]
        if feet_z and min(feet_z) > float(self.pcfg["max_lowest_foot_z_m"]):
            reasons.append("feet_off_floor")
        if self._last_accepted is not None:
            t_prev, hip_prev = self._last_accepted
            gap = float(t_s - t_prev)
            if gap <= float(self.pcfg["speed_check_max_gap_s"]):
                v = (mid_hip - hip_prev) / gap
                diag["hip_speed_xy_m_s"] = float(np.linalg.norm(v[:2]))
                diag["hip_speed_z_m_s"] = float(abs(v[2]))
                if diag["hip_speed_xy_m_s"] > float(self.pcfg["max_horizontal_speed_m_s"]):
                    reasons.append("hip_horizontal_speed_outlier")
                if diag["hip_speed_z_m_s"] > float(self.pcfg["max_vertical_speed_m_s"]):
                    reasons.append("hip_vertical_speed_outlier")
        return reasons, diag, mid_hip

    # ---- one frame -------------------------------------------------------------------------------------------------
    def observe(self, sk: Skeleton3D, *, bridged_trunk_indices: tuple[int, ...] = ()) -> CalibrationObservation:
        p = np.asarray(sk.points_m)
        if p.shape != (NUM_KEYPOINTS, 3):
            raise ValueError(f"points_m must be ({NUM_KEYPOINTS}, 3)")
        t_s = float(sk.t_capture_s)
        if not math.isfinite(t_s) or (self._t_last is not None and not t_s > self._t_last):
            raise ValueError("t_capture_s must be finite and strictly increasing")
        self._t_last = t_s
        recal = None
        if self.state == "calibrated":
            t_ok = self._last_accepted[0] if self._last_accepted is not None else self._t_calibrated
            lost_for = t_s - float(t_ok)
            if lost_for > float(self.cfg["recalibrate_after_lost_s"]):
                self._restart("lost_too_long")
                recal = "lost_too_long"
            else:
                reasons, diag, mid_hip = self._plausibility_reasons(
                    sk, t_s, bridged_trunk_indices=bridged_trunk_indices,
                )
                accepted = not reasons
                if accepted:
                    self._last_accepted = (t_s, mid_hip.copy())
                    if self.refine_segments:
                        self._refine(sk)
                return CalibrationObservation(state="calibrated", calibrated=True, frame_accepted=accepted,
                                              reasons=tuple(reasons), diagnostics=diag)
        return self._calibration_frame(sk, t_s, recal)

    def _calibration_frame(self, sk: Skeleton3D, t_s: float, recal: str | None) -> CalibrationObservation:
        reasons, m = self.standing_reasons(sk)
        if reasons:
            return CalibrationObservation(state=self.state, calibrated=False, reasons=("calibrating", *reasons),
                                          recalibrated=recal, diagnostics={"samples": len(self._samples)})
        gap_restart = self._t_last_sample is not None and \
            t_s - self._t_last_sample > float(self.cfg["max_sample_gap_s"])
        if gap_restart:
            self._samples = []
            self._t_first = None
            self.n_gap_restarts += 1
        self._t_last_sample = t_s
        self._samples.append(m)
        if self._t_first is None:
            self._t_first = t_s
            self.state = "collecting"
        if t_s - self._t_first >= float(self.cfg["calibration_s"]) and \
                len(self._samples) >= int(self.cfg["min_calibration_samples"]):
            result, why = self._finalize(t_s)
            if result is None:
                self._restart(why)
                self._samples = [m]                    # the frame itself starts the new collection
                self._t_first = t_s
                self._t_last_sample = t_s
                self.state = "collecting"
                return CalibrationObservation(state=self.state, calibrated=False, sample_accepted=True,
                                              reasons=("calibrating", why), recalibrated=why,
                                              diagnostics={"samples": 1})
            self.result = result
            self.state = "calibrated"
            self._t_calibrated = t_s
            self._last_accepted = None
            if self.refine_segments:
                self._seed_refinement()
            return CalibrationObservation(state="calibrated", calibrated=True, just_calibrated=True,
                                          sample_accepted=True, reasons=("calibrating",), recalibrated=recal,
                                          diagnostics={"samples": len(self._samples), "scale": result.scale})
        return CalibrationObservation(state=self.state, calibrated=False, sample_accepted=True,
                                      reasons=("calibrating",), recalibrated=recal,
                                      diagnostics={"samples": len(self._samples)})
