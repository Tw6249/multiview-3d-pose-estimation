"""Ported from g1_imitation/core/s1_vision_tracker.py (RTMW27VisionTracker.process_frame / update_3d_state DETECT /
TRACK state machine) and scripts/hik_realtime_stream.py (forced DETECT every 15 passes) (git 97c45ce + working tree
2026-11-11). Changes: the implicit mode flag is replaced by explicit, per-view decisions computed from the prior
Skeleton3D and the previous 2D result; three named policies; a new "on_loss" policy; mean confidences are taken over
VALID cameras only (the old code averaged all cameras); no image is touched here.

When does the 2D backend run the person detector (YOLOX) instead of cropping from the reprojected prior skeleton?

Input:   PriorAssessment of the prior Skeleton3D (see assess_prior), the bundle's valid-camera mask, per view whether
         the prior reprojects into the image (enough in-image points), and the previous 2D confidences (N, 27) the
         policy itself recorded through observe().
Output:  DetectionPlan: (N,) bool `detect` (run the detector on that view this bundle), a reason per view, and
         whether the prior box may be used to choose among several detections; retry(): views to re-detect in the
         SAME bundle after a weak pose result (old live loop behaviour, every_n only by default).
Units / frames / time: confidences in [0, 1]; ages in seconds of capture time (camera PTP, t_capture_s).
Failure: invalid camera views are never scheduled for detection (they get confidence 0 in the backend). An unknown
         mode or an inconsistent array shape raises ValueError. A policy never invents a box; it only decides.
Verification: g1_teleop/tests/test_perc_2d_policy.py (pure logic) and test_perc_2d_backend.py (mock detector
         counting calls inside OrtRtmwBackend: on_loss calls it only when the prior is unusable).

Policies (重构方案 §3.2 "首帧全图运行轻量检测器，后续帧利用上一帧关键点包络外推 ROI（丢失时重触发全局检测）"):
  every_frame  old class default (use_detector_every_frame=True, scripts/hik_live_pose_demo.py): detector on every
               valid view every bundle; a usable prior only picks the candidate nearest to the reprojected box and
               replaces a missed detection.
  every_n      old live loop (scripts/hik_realtime_stream.py: use_detector_every_frame=False, DETECT forced every 15
               passes): crops from the prior; detector on all views every n-th pass or when the prior is unusable;
               if the pose result's mean confidence < min_mean_confidence the SAME bundle is re-run with detector
               crops (old fallback; costs a second pose pass).
  on_loss      new default: detector only where the prior cannot place the crop: prior unusable (absent, LOST, too
               few valid points, stale), prior not reprojecting into a view, a view whose previous result had too
               few confident points, or a previous overall mean confidence below min_mean_confidence.
               No same-bundle re-run unless retry_same_frame is set.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..contracts.messages import Skeleton3D

POLICY_MODES = ("every_frame", "every_n", "on_loss")


@dataclass(frozen=True)
class PolicyConfig:
    mode: str = "on_loss"
    every_n: int = 15                       # old live loop: n_pass % 15 == 0 -> DETECT
    min_valid_prior_points: int = 14        # old min_valid_3d_points_for_track
    max_prior_age_s: float = 0.5            # capture-time age of the prior vs the bundle (new)
    min_in_image_points: int = 3            # old _reproject_3d_bbox in-FOV rule
    view_point_confidence: float = 0.30     # a 2D point counts as found at/above this (live triangulator c_min)
    min_view_points: int = 6                # on_loss: fewer found points in a view's previous result -> detect there
    min_mean_confidence: float = 0.45       # old fallback_min_mean_conf (mean over valid views here)
    retry_same_frame: bool | None = None    # None -> True for every_n (old), False otherwise

    def validate(self) -> None:
        if self.mode not in POLICY_MODES:
            raise ValueError(f"detection policy mode {self.mode!r} not in {POLICY_MODES}")
        if self.every_n < 1:
            raise ValueError("every_n must be >= 1")
        if self.min_valid_prior_points < 1 or self.min_in_image_points < 1 or self.min_view_points < 0:
            raise ValueError("point-count thresholds must be positive")
        if not (0.0 <= self.view_point_confidence <= 1.0 and 0.0 <= self.min_mean_confidence <= 1.0):
            raise ValueError("confidence thresholds must be in [0, 1]")
        if not (self.max_prior_age_s > 0.0):
            raise ValueError("max_prior_age_s must be positive")

    @property
    def retry_enabled(self) -> bool:
        return (self.mode == "every_n") if self.retry_same_frame is None else bool(self.retry_same_frame)

    @classmethod
    def from_dict(cls, d: dict, mode: str | None = None) -> "PolicyConfig":
        keys = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in d.items() if k in keys}
        if mode is not None:
            kw["mode"] = mode
        cfg = cls(**kw)
        cfg.validate()
        return cfg


@dataclass(frozen=True)
class PriorAssessment:
    usable: bool
    reason: str          # "ok" | "no_prior" | "lost" | "too_few_points" | "stale" | "from_future" | "bad_time"
    n_valid: int
    age_s: float


def assess_prior(prior: Skeleton3D | None, t_capture_s: float, cfg: PolicyConfig) -> PriorAssessment:
    """Can `prior` (the previous Skeleton3D) place this bundle's crops? Only capture times are compared."""
    if prior is None:
        return PriorAssessment(False, "no_prior", 0, math.nan)
    valid = np.asarray(prior.valid, dtype=bool) & np.all(np.isfinite(np.asarray(prior.points_m)), axis=1)
    n_valid = int(np.count_nonzero(valid))
    age = float(t_capture_s) - float(prior.t_capture_s)
    if prior.tracking_state == "LOST":
        return PriorAssessment(False, "lost", n_valid, age)
    if n_valid < cfg.min_valid_prior_points:
        return PriorAssessment(False, "too_few_points", n_valid, age)
    if not math.isfinite(age):
        return PriorAssessment(False, "bad_time", n_valid, age)
    if age < 0.0:
        return PriorAssessment(False, "from_future", n_valid, age)
    if age > cfg.max_prior_age_s:
        return PriorAssessment(False, "stale", n_valid, age)
    return PriorAssessment(True, "ok", n_valid, age)


@dataclass
class DetectionPlan:
    detect: np.ndarray                  # (N,) bool: run the detector on this view
    reasons: list[str]                  # per view: why (or why not)
    prior_for_selection: bool           # a usable prior box may disambiguate several detections
    pass_index: int
    retry_allowed: bool


@dataclass
class _ViewStats:
    n_found: int
    mean_conf: float


@dataclass
class DetectionPolicy:
    cfg: PolicyConfig = field(default_factory=PolicyConfig)
    _pass: int = 0
    _prev_views: list | None = None          # list[_ViewStats | None] of the previous result
    _prev_mean: float = math.nan

    def __post_init__(self) -> None:
        self.cfg.validate()

    @property
    def mode(self) -> str:
        return self.cfg.mode

    def reset(self) -> None:
        self._pass = 0
        self._prev_views = None
        self._prev_mean = math.nan

    def plan(self, valid_views: np.ndarray, prior: PriorAssessment, prior_box_ok: np.ndarray) -> DetectionPlan:
        """Decide this bundle's detector views. `prior_box_ok[c]`: the prior reprojects into view c with at least
        cfg.min_in_image_points in-image points (computed by the backend; all False when the prior is unusable)."""
        valid = np.asarray(valid_views, dtype=bool)
        box_ok = np.asarray(prior_box_ok, dtype=bool)
        if valid.ndim != 1 or box_ok.shape != valid.shape:
            raise ValueError("valid_views and prior_box_ok must be (N,) arrays of the same length")
        n = valid.shape[0]
        k = self._pass
        self._pass += 1
        prev_low = math.isfinite(self._prev_mean) and self._prev_mean < self.cfg.min_mean_confidence
        detect = np.zeros(n, dtype=bool)
        reasons = ["invalid_camera"] * n
        mode = self.cfg.mode
        if mode == "every_frame":
            for c in range(n):
                if valid[c]:
                    detect[c], reasons[c] = True, "every_frame"
            # old TRACK mode: the reprojected box disambiguates whenever the prior is usable. (The old low-mean switch
            # to DETECT_MODE was overwritten by update_3d_state in the same loop iteration whenever the 3D state had
            # >= 14 points, so it is not reproduced.)
            return DetectionPlan(detect, reasons, bool(prior.usable), k, False)
        if mode == "every_n":
            forced = (k % self.cfg.every_n) == 0
            for c in range(n):
                if not valid[c]:
                    continue
                if forced:
                    detect[c], reasons[c] = True, f"every_n:{self.cfg.every_n}"
                elif not prior.usable:
                    detect[c], reasons[c] = True, f"prior:{prior.reason}"
                else:
                    reasons[c] = "prior_crop"
            # old live loop: a forced / fallback DETECT pass selected by area x score without the prior
            return DetectionPlan(detect, reasons, False, k, self.cfg.retry_enabled and not bool(detect.any()))
        # on_loss
        for c in range(n):
            if not valid[c]:
                continue
            if not prior.usable:
                detect[c], reasons[c] = True, f"prior:{prior.reason}"
            elif not box_ok[c]:
                detect[c], reasons[c] = True, "prior_outside_view"
            elif prev_low:
                detect[c], reasons[c] = True, "low_mean_confidence"
            elif self._prev_views is None or c >= len(self._prev_views) or self._prev_views[c] is None:
                detect[c], reasons[c] = True, "no_previous_result"
            elif self._prev_views[c].n_found < self.cfg.min_view_points:
                detect[c], reasons[c] = True, "few_points_in_view"
            else:
                reasons[c] = "prior_crop"
        return DetectionPlan(detect, reasons, bool(prior.usable), k, self.cfg.retry_enabled)

    def retry(self, plan: DetectionPlan, conf: np.ndarray, valid_views: np.ndarray) -> np.ndarray:
        """Views to re-run with detector crops in the same bundle (only views that used prior crops)."""
        valid = np.asarray(valid_views, dtype=bool)
        out = np.zeros(valid.shape[0], dtype=bool)
        if not plan.retry_allowed:
            return out
        c = np.asarray(conf, dtype=np.float64)
        cropped_from_prior = valid & ~plan.detect
        if not cropped_from_prior.any():
            return out
        if self.cfg.mode == "every_n":
            # old: mean over the whole result < threshold -> DETECT re-run of every camera
            if _mean_over(c, valid) < self.cfg.min_mean_confidence:
                out[valid] = True
            return out
        found = np.sum(c >= self.cfg.view_point_confidence, axis=1)
        return cropped_from_prior & (found < self.cfg.min_view_points)

    def observe(self, conf: np.ndarray, valid_views: np.ndarray) -> None:
        """Record the final 2D confidences (N, 27) of this bundle for the next plan()."""
        c = np.asarray(conf, dtype=np.float64)
        valid = np.asarray(valid_views, dtype=bool)
        if c.ndim != 2 or c.shape[0] != valid.shape[0]:
            raise ValueError("conf must be (N, 27) matching valid_views")
        self._prev_views = [(_ViewStats(int(np.sum(c[i] >= self.cfg.view_point_confidence)), float(np.mean(c[i])))
                             if valid[i] else None) for i in range(valid.shape[0])]
        self._prev_mean = _mean_over(c, valid)


def _mean_over(conf: np.ndarray, valid: np.ndarray) -> float:
    return float(np.mean(conf[valid])) if np.any(valid) else math.nan


def make_policy(cfg_dict: dict, mode: str | None = None) -> DetectionPolicy:
    return DetectionPolicy(PolicyConfig.from_dict(cfg_dict, mode))
