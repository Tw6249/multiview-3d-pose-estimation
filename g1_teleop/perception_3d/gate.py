"""Ported from g1_imitation/core/realtime_reference_gate.py (git 97c45ce + working tree 2026-11-11). Changes: only
HumanFrameGate is ported; the gate runs its OWN start-up calibration (old: the IK's calibration flag drove it) and needs
min_calibration_samples standing samples spanning calibration_s (old: >= 3 samples, which the 2026-11-11 report
called fragile); it labels every frame with a contracts tracking_state (OK / DEGRADED / LOST, 重构方案 §3.3) and keeps
a streak counter of consecutive not-OK frames (and their capture-time duration) for the "5 consecutive degraded frames"
rule of 重构方案 §5.3; per-joint support comes from the triangulation's TRUE inlier counts (the old counts were
clamped to >= 2); a "lost too long" event immediately restarts calibration on the same frame (the old live script did
this outside the gate); the trajectory-side LossFallback was not ported (it belongs to the reference / safety layer).

Whole-frame plausibility gate for golden-27 skeletons. It NEVER modifies points: it accepts, rejects and labels.

Input   inspect(points (27, 3) m world W (filtered; NaN = unknown), valid (27,), n_views (27,) supporting inlier
        cameras of THIS bundle (0 for points only held by the filter), reproj_px (27,) px, t_capture_s).
Phases  calibrating: a frame is a calibration sample only if it looks like a real standing person - supported trunk
            (each hip / shoulder >= min_trunk_views views and reprojection <= max_trunk_reprojection_px), complete
            trunk + legs, both ankles <= max_standing_ankle_z_m, mid-hip height / mean leg length within
            standing_hip_to_leg_ratio_range, left / right leg ratio within leg_symmetry_ratio_range. When
            >= min_calibration_samples samples span >= calibration_s the medians (mid-hip height, torso, hip / shoulder
            width, thighs, shanks) are frozen; a median mid-hip height outside standing_hip_height_m_range restarts
            the calibration (event "restarted_implausible"). Calibration frames are never OK.
        tracking: supported trunk; every measured segment within [length_ratio_min, length_ratio_max] x its median;
            mid-hip height within hip_height_ratio_range x the standing height; lowest ankle / heel <=
            max_lowest_foot_z_m; mid-hip horizontal / vertical speed since the last ACCEPTED frame below the limits
            (skipped when that frame is older than speed_check_max_gap_s). No accepted frame for
            recalibrate_after_lost_s drops the reference and restarts calibration (event "dropped_lost_too_long").
Output  GateResult: tracking_state "OK" (accepted and every CORE_TRACKING_JOINT has >= min_core_views supporting
        views) | "DEGRADED" (trunk present but calibrating, rejected, or a core joint under-supported) | "LOST" (a trunk
        point is unknown); accepted (plausibility only); reasons; phase; calibration_sample; calibration_event;
        consecutive_not_ok (frames since the last OK frame, this one included; 0 when OK); not_ok_for_s (capture-time
        since the last OK frame, inf if none yet); low_support (core joints under min_core_views); diagnostics.
Units / frames: metres, m/s, world W, floor z = 0. Time base: t_capture_s (PTP s), strictly increasing (ValueError).
Thresholds are engineering choices copied from g1_imitation/config/realtime_reference_gate.json (not validated human
statistics); see configs/perception_3d.json. Failure behaviour: bad shapes / time raise ValueError.
Verified by g1_teleop/tests/test_perc_core_gate.py (synthetic + real live-log standing sequence, bone-length / hip /
speed / support rejections, tracking_state and streak cases, recalibration, inputs never modified).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..config import load_config
from ..contracts.keypoints import CORE_TRACKING_JOINTS, KP, LEGS, NUM_KEYPOINTS, TRUNK, indices
from .triangulation import check_section

SEGMENTS: dict[str, tuple[str, str]] = {
    "hip_width": ("left_hip", "right_hip"),
    "shoulder_width": ("left_shoulder", "right_shoulder"),
    "left_thigh": ("left_hip", "left_knee"),
    "right_thigh": ("right_hip", "right_knee"),
    "left_shank": ("left_knee", "left_ankle"),
    "right_shank": ("right_knee", "right_ankle"),
}
FLOOR_POINTS = ("left_ankle", "right_ankle", "left_heel", "right_heel")
GATE_KEYS = ("min_core_views", "min_trunk_views", "max_trunk_reprojection_px", "calibration_s",
             "min_calibration_samples", "standing_hip_height_m_range", "max_standing_ankle_z_m",
             "standing_hip_to_leg_ratio_range", "leg_symmetry_ratio_range", "length_ratio_min", "length_ratio_max",
             "hip_height_ratio_range", "max_lowest_foot_z_m", "max_horizontal_speed_m_s", "max_vertical_speed_m_s",
             "speed_check_max_gap_s", "recalibrate_after_lost_s")
OPTIONAL_GATE_KEYS = ("standing_shoulder_width_m_range", "standing_torso_length_m_range",
                      "standing_hip_width_m_range", "calibration_max_xy_radius_m")
_META_KEYS = frozenset({"source", "notes"})
_TRUNK = indices(TRUNK)
_BODY = indices(TRUNK + LEGS)
_CORE = indices(CORE_TRACKING_JOINTS)


def _range(v, name: str) -> tuple[float, float]:
    lo, hi = float(v[0]), float(v[1])
    if not lo < hi:
        raise ValueError(f"gate.{name} must be an increasing [lo, hi] pair")
    return lo, hi


def _opt_range(cfg: dict, name: str) -> tuple[float, float] | None:
    v = cfg.get(name)
    return None if v is None else _range(v, name)


@dataclass(frozen=True)
class GateResult:
    tracking_state: str
    accepted: bool
    reasons: tuple[str, ...]
    phase: str                          # "calibrating" | "tracking" (phase the frame was judged in)
    calibration_sample: bool = False
    calibration_event: str | None = None   # None | "complete" | "restarted_implausible" | "dropped_lost_too_long"
    consecutive_not_ok: int = 0
    not_ok_for_s: float = 0.0
    low_support: tuple[str, ...] = ()
    diagnostics: dict = field(default_factory=dict)


class HumanFrameGate:
    def __init__(self, cfg: dict | None = None) -> None:
        c = dict(load_config("perception_3d")["gate"] if cfg is None else cfg)
        missing = [k for k in GATE_KEYS if k not in c]
        allowed = set(GATE_KEYS) | set(OPTIONAL_GATE_KEYS) | _META_KEYS
        unknown = [k for k in c if k not in allowed]
        if missing or unknown:
            raise ValueError(f"perception_3d.gate: missing keys {missing}, unknown keys {unknown}")
        self.cfg = c
        self.min_core_views = int(c["min_core_views"])
        self.min_trunk_views = int(c["min_trunk_views"])
        self.max_trunk_reproj = float(c["max_trunk_reprojection_px"])
        self.calibration_s = float(c["calibration_s"])
        self.min_samples = int(c["min_calibration_samples"])
        self.hip_height_range = _range(c["standing_hip_height_m_range"], "standing_hip_height_m_range")
        self.shoulder_width_range = _opt_range(c, "standing_shoulder_width_m_range")
        self.torso_length_range = _opt_range(c, "standing_torso_length_m_range")
        self.hip_width_range = _opt_range(c, "standing_hip_width_m_range")
        max_xy = c.get("calibration_max_xy_radius_m")
        if max_xy is None:
            self.calib_max_xy_radius: float | None = None
        else:
            self.calib_max_xy_radius = float(max_xy)
            if not (math.isfinite(self.calib_max_xy_radius) and self.calib_max_xy_radius > 0.0):
                raise ValueError("gate.calibration_max_xy_radius_m must be finite and > 0")
        self.max_standing_ankle_z = float(c["max_standing_ankle_z_m"])
        self.hip_leg_range = _range(c["standing_hip_to_leg_ratio_range"], "standing_hip_to_leg_ratio_range")
        self.leg_sym_range = _range(c["leg_symmetry_ratio_range"], "leg_symmetry_ratio_range")
        self.len_lo, self.len_hi = float(c["length_ratio_min"]), float(c["length_ratio_max"])
        self.hip_ratio_range = _range(c["hip_height_ratio_range"], "hip_height_ratio_range")
        self.max_lowest_foot_z = float(c["max_lowest_foot_z_m"])
        self.max_v_xy = float(c["max_horizontal_speed_m_s"])
        self.max_v_z = float(c["max_vertical_speed_m_s"])
        self.speed_gap = float(c["speed_check_max_gap_s"])
        self.lost_s = float(c["recalibrate_after_lost_s"])
        if not 0.0 < self.len_lo < 1.0 < self.len_hi:
            raise ValueError("gate: the length ratio interval must contain one")
        if self.min_samples < 3 or self.calibration_s < 0.0:
            raise ValueError("gate: at least three calibration samples and a non-negative calibration_s required")
        if self.min_core_views < 2 or self.min_trunk_views < 2:
            raise ValueError("gate: supporting views below 2 cannot mean a triangulated point")
        self.reset()

    # ---- state ------------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self._samples: list[dict[str, float]] = []
        self._sample_t: list[float] = []
        self._reference: dict[str, float] | None = None
        self._calibrated_at: float | None = None
        self._last_accepted: tuple[float, np.ndarray] | None = None
        self._last_time: float | None = None
        self._last_ok_t: float | None = None
        self._not_ok = 0

    def request_recalibration(self) -> None:
        """Drop the reference (e.g. the operator changed); the next frames calibrate again. Streak state is kept."""
        self._samples, self._sample_t = [], []
        self._reference = None
        self._calibrated_at = None
        self._last_accepted = None

    @property
    def calibrated(self) -> bool:
        return self._reference is not None

    @property
    def reference(self) -> dict[str, float] | None:
        return None if self._reference is None else dict(self._reference)

    # ---- measurements -----------------------------------------------------------------------------------------------
    @staticmethod
    def measure(p: np.ndarray) -> dict[str, float]:
        """Mid-hip height, torso length and every segment whose two endpoints are known (metres)."""
        m = {"hip_height": float(0.5 * (p[KP["left_hip"], 2] + p[KP["right_hip"], 2]))}
        mid_hip = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
        mid_sh = 0.5 * (p[KP["left_shoulder"]] + p[KP["right_shoulder"]])
        m["torso"] = float(np.linalg.norm(mid_sh - mid_hip))
        for name, (a, b) in SEGMENTS.items():
            if np.all(np.isfinite(p[[KP[a], KP[b]]])):
                m[name] = float(np.linalg.norm(p[KP[b]] - p[KP[a]]))
        return m

    def _support_reasons(self, n_views: np.ndarray, reproj: np.ndarray) -> list[str]:
        reasons = []
        if np.any(n_views[_TRUNK] < self.min_trunk_views):
            reasons.append("trunk_few_views")
        err = reproj[_TRUNK]
        if not np.all(np.isfinite(err)) or np.any(err > self.max_trunk_reproj):
            reasons.append("trunk_reprojection_outlier")
        return reasons

    def _standing_reasons(self, p: np.ndarray, m: dict[str, float]) -> list[str]:
        reasons = []
        if max(p[KP["left_ankle"], 2], p[KP["right_ankle"], 2]) > self.max_standing_ankle_z:
            reasons.append("ankles_not_on_floor")
        legs = [m.get(f"{s}_thigh", math.nan) + m.get(f"{s}_shank", math.nan) for s in ("left", "right")]
        if not np.all(np.isfinite(legs)) or min(legs) <= 0.0:
            return reasons + ["legs_missing"]
        lo, hi = self.hip_leg_range
        if not lo <= m["hip_height"] / float(np.mean(legs)) <= hi:
            reasons.append("hip_height_vs_leg_length")
        lo, hi = self.leg_sym_range
        if not lo <= legs[0] / legs[1] <= hi:
            reasons.append("leg_asymmetry")
        if self.calib_max_xy_radius is not None:
            mid_hip = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
            if math.hypot(float(mid_hip[0]), float(mid_hip[1])) > self.calib_max_xy_radius:
                reasons.append("calibration_outside_workspace")
        # Per-sample rejection for extreme cross-person multi-view glitches (> 2x upper anatomical limit)
        # so mixed frames cannot poison a standing operator's calibration buffer.
        if self.shoulder_width_range is not None and m.get("shoulder_width", 0.0) > 2.0 * self.shoulder_width_range[1]:
            reasons.append("shoulder_width_implausible")
        if self.torso_length_range is not None and m.get("torso", 0.0) > 2.0 * self.torso_length_range[1]:
            reasons.append("torso_length_implausible")
        if self.hip_width_range is not None and m.get("hip_width", 0.0) > 2.0 * self.hip_width_range[1]:
            reasons.append("hip_width_implausible")
        return reasons

    # ---- per frame --------------------------------------------------------------------------------------------------
    def _calibrating(self, p, n_views, reproj, t, trunk_ok, reasons: list[str], diag: dict):
        """Returns (state, calibration_sample, calibration_event)."""
        reasons.append("calibrating")
        if not trunk_ok:
            reasons.append("trunk_missing")
            diag["calibration_samples"] = len(self._samples)
            return "LOST", False, None
        sample = False
        event = None
        if not np.all(np.isfinite(p[_BODY])):
            reasons.append("body_incomplete")
        else:
            m = self.measure(p)
            bad = self._support_reasons(n_views, reproj) + self._standing_reasons(p, m)
            if bad:
                reasons.extend(bad)
            else:
                self._samples.append(m)
                self._sample_t.append(t)
                sample = True
        span = (self._sample_t[-1] - self._sample_t[0]) if self._sample_t else 0.0
        if len(self._samples) >= self.min_samples and span >= self.calibration_s:
            keys = set.intersection(*(set(s) for s in self._samples))
            ref = {k: float(np.median([s[k] for s in self._samples])) for k in sorted(keys)}
            implausible: list[str] = []
            lo, hi = self.hip_height_range
            if not lo <= ref["hip_height"] <= hi:
                implausible.append("calibration_implausible_hip_height")
                diag["standing_hip_height_m"] = ref["hip_height"]
            for key, rng, rsn in (
                ("shoulder_width", self.shoulder_width_range, "calibration_implausible_shoulder_width"),
                ("torso", self.torso_length_range, "calibration_implausible_torso_length"),
                ("hip_width", self.hip_width_range, "calibration_implausible_hip_width"),
            ):
                if rng is not None and key in ref and not rng[0] <= ref[key] <= rng[1]:
                    implausible.append(rsn)
                    diag[f"standing_{key}_m"] = ref[key]
            if implausible:
                reasons.extend(implausible)
                self._samples, self._sample_t = [], []
                event = "restarted_implausible"
            else:
                self._reference = ref
                self._calibrated_at = t
                self._last_accepted = None
                event = "complete"
        diag["calibration_samples"] = len(self._samples)
        diag["calibration_span_s"] = span
        return "DEGRADED", sample, event

    def _tracking(self, p, n_views, reproj, t, reasons: list[str], diag: dict) -> bool:
        reasons.extend(self._support_reasons(n_views, reproj))
        m = self.measure(p)
        ref = self._reference
        for name, value in m.items():
            if name == "hip_height" or name not in ref:
                continue
            ratio = value / max(ref[name], 1e-6)
            diag[f"{name}_ratio"] = ratio
            if not self.len_lo <= ratio <= self.len_hi:
                reasons.append(f"{name}_length_outlier")
        h_ratio = m["hip_height"] / max(ref["hip_height"], 1e-6)
        diag["hip_height_ratio"] = h_ratio
        lo, hi = self.hip_ratio_range
        if not lo <= h_ratio <= hi:
            reasons.append("hip_height_outlier")
        feet_z = [float(p[KP[n], 2]) for n in FLOOR_POINTS if np.all(np.isfinite(p[KP[n]]))]
        if feet_z and min(feet_z) > self.max_lowest_foot_z:
            reasons.append("feet_off_floor")
        mid_hip = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
        if self._last_accepted is not None:
            t_prev, hip_prev = self._last_accepted
            gap = t - t_prev
            if gap <= self.speed_gap:
                v = (mid_hip - hip_prev) / gap
                diag["hip_speed_xy_m_s"] = float(np.linalg.norm(v[:2]))
                diag["hip_speed_z_m_s"] = float(abs(v[2]))
                if diag["hip_speed_xy_m_s"] > self.max_v_xy:
                    reasons.append("hip_horizontal_speed_outlier")
                if diag["hip_speed_z_m_s"] > self.max_v_z:
                    reasons.append("hip_vertical_speed_outlier")
        accepted = not reasons
        if accepted:
            self._last_accepted = (t, mid_hip.copy())
        return accepted

    def inspect(self, points: np.ndarray, valid: np.ndarray, n_views: np.ndarray, reproj_px: np.ndarray,
                t_capture_s: float) -> GateResult:
        p = np.asarray(points, dtype=np.float64)
        v = np.asarray(valid, dtype=bool)
        nv = np.asarray(n_views)
        rp = np.asarray(reproj_px, dtype=np.float64)
        t = float(t_capture_s)
        if p.shape != (NUM_KEYPOINTS, 3) or v.shape != (NUM_KEYPOINTS,) or nv.shape != (NUM_KEYPOINTS,) \
                or rp.shape != (NUM_KEYPOINTS,):
            raise ValueError("gate expects points (27, 3), valid / n_views / reproj_px (27,)")
        if not math.isfinite(t):
            raise ValueError("t_capture_s must be finite")
        if self._last_time is not None and not t > self._last_time:
            raise ValueError(f"t_capture_s must strictly increase ({t} after {self._last_time}); call reset()")
        self._last_time = t
        # a point the caller marks invalid is unknown for the gate even if its row holds numbers
        p = np.where(v[:, None], p, np.nan)
        nv = np.where(v, nv, 0)
        trunk_ok = bool(np.all(np.isfinite(p[_TRUNK])))
        low = tuple(CORE_TRACKING_JOINTS[i] for i in range(len(_CORE)) if nv[_CORE[i]] < self.min_core_views)

        reasons: list[str] = []
        diag: dict = {}
        sample, event, accepted = False, None, False
        if self._reference is not None:
            t_ok = self._last_accepted[0] if self._last_accepted is not None else self._calibrated_at
            lost_for = t - t_ok
            if lost_for > self.lost_s:
                diag["lost_for_s"] = lost_for
                reasons.append("lost_too_long")
                self.request_recalibration()
                event = "dropped_lost_too_long"
        if self._reference is None:
            phase = "calibrating"
            state, sample, ev = self._calibrating(p, nv, rp, t, trunk_ok, reasons, diag)
            event = ev or event
        else:
            phase = "tracking"
            if not trunk_ok:
                reasons.append("trunk_missing")
                state = "LOST"
            else:
                accepted = self._tracking(p, nv, rp, t, reasons, diag)
                if accepted and low:
                    reasons.append("core_low_support")
                state = "OK" if accepted and not low else "DEGRADED"

        if state == "OK":
            self._not_ok = 0
            self._last_ok_t = t
            not_ok_for = 0.0
        else:
            self._not_ok += 1
            not_ok_for = math.inf if self._last_ok_t is None else t - self._last_ok_t
        return GateResult(tracking_state=state, accepted=accepted, reasons=tuple(reasons), phase=phase,
                          calibration_sample=sample, calibration_event=event, consecutive_not_ok=self._not_ok,
                          not_ok_for_s=not_ok_for, low_support=low, diagnostics=diag)
