"""Pose-alignment gate before engaging (重构方案 §5.3 POSE_ALIGNMENT). New in g1_teleop; no g1_imitation source.

Purpose: the reference may only be blended in (the 2 s cosine CLUTCH of controller.py) after the operator has stood
in a pose the robot already holds, so engaging never asks for a step change of the joints.

Input (one update per 50 Hz policy tick while the controller is in STANCE)
  t_s        host monotonic time of the tick (s, contracts.conventions.host_now_s), strictly increasing.
  q_ref      (29,) rad, SDK order: the conditioned reference joints CLUTCH would blend in (after reference
             conditioning and the loss fallback).
  q_meas     (29,) rad, SDK order: measured robot joints (LowState_ on hardware, the bench state in simulation).
  trackable  bool: the reference is fresh, its status is in engage.require_reference_status and the loss fallback
             reports "tracking".
Output: AlignmentStatus
  passed      the condition has held at every update over the last hold_s seconds.
  held_s      seconds the condition has held continuously (NaN when it does not hold now).
  reason      "aligned" | "holding" | "not_trackable" | "deviation" | "nonfinite" | "disabled".
  deviations_rad (29,) |q_ref - q_meas| (NaN when not trackable or non-finite); thresholds_rad (29,) (inf = excluded);
  blocking    included joints with deviation >= threshold, worst first; worst_joint / worst_dev_rad over the
              included joints.
Rule: condition(t) = trackable AND every included joint |q_ref - q_meas| < threshold (strict, 重构方案 "< 0.25 rad").
  passed(t) = condition at every update in [t - hold_s, t], with no gap between updates > max_update_gap_s (a gap
  restarts the hold). Default configs/wbc_controller.json::pose_alignment = the 重构方案 values: 0.25 rad on all 29
  joints, hold 1.0 s, nothing excluded. Thresholds per robot-spec group and per joint are configurable (joint
  override > group override > default); groups and joints can be excluded. No root pose is checked.
Units: rad, s. Frame: joint space.
Failure behaviour: wrong shapes, non-increasing time, unknown joint / group names or non-positive thresholds raise
  ValueError; non-finite q_ref or q_meas never pass (reason "nonfinite", hold restarted).
Verification: g1_teleop/tests/test_wbc_core_alignment.py (pass / fail / hold time / exclusions / gaps, vectorised
  series == stepwise gate) and the offline feasibility evaluation on recorded references
  (python -m g1_teleop.tools.alignment_feasibility). Never run with a live operator or a robot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..contracts.robot_spec import RobotSpec

REASONS = ("aligned", "holding", "not_trackable", "deviation", "nonfinite", "disabled")
_EPS_S = 1e-9


@dataclass(frozen=True)
class AlignmentConfig:
    joint_names: tuple[str, ...]
    thresholds_rad: np.ndarray        # (n,), +inf for excluded joints
    included: np.ndarray              # (n,) bool
    hold_s: float
    max_update_gap_s: float
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: dict, spec: RobotSpec) -> "AlignmentConfig":
        """Build from configs/wbc_controller.json::pose_alignment (or an override of it)."""
        names = tuple(spec.joint_names)

        def index(joint: str) -> int:
            if joint not in names:
                raise ValueError(f"pose_alignment: unknown joint {joint!r}")
            return names.index(joint)

        default = float(d.get("max_abs_dev_rad", 0.25))
        thr = np.full(len(names), default, dtype=np.float64)
        for group, value in d.get("group_max_abs_dev_rad", {}).items():
            if group not in spec.groups:
                raise ValueError(f"pose_alignment: unknown joint group {group!r}")
            thr[spec.group_indices(group)] = float(value)
        for joint, value in d.get("joint_max_abs_dev_rad", {}).items():
            thr[index(joint)] = float(value)
        included = np.ones(len(names), dtype=bool)
        for group in d.get("exclude_groups", []):
            if group not in spec.groups:
                raise ValueError(f"pose_alignment: unknown joint group {group!r}")
            included[spec.group_indices(group)] = False
        for joint in d.get("exclude_joints", []):
            included[index(joint)] = False
        if not included.any():
            raise ValueError("pose_alignment excludes every joint")
        if not np.all(np.isfinite(thr[included])) or np.any(thr[included] <= 0.0):
            raise ValueError("pose_alignment thresholds must be finite and positive")
        thr[~included] = np.inf
        hold_s = float(d.get("hold_s", 1.0))
        gap = float(d.get("max_update_gap_s", 0.1))
        if not (math.isfinite(hold_s) and hold_s >= 0.0) or not (math.isfinite(gap) and gap > 0.0):
            raise ValueError("pose_alignment: hold_s must be >= 0 and max_update_gap_s > 0")
        return cls(joint_names=names, thresholds_rad=thr, included=included, hold_s=hold_s, max_update_gap_s=gap,
                   enabled=bool(d.get("enabled", True)))

    def describe(self) -> dict:
        inc = self.included
        return {"enabled": self.enabled, "hold_s": self.hold_s, "max_update_gap_s": self.max_update_gap_s,
                "excluded_joints": [n for n, i in zip(self.joint_names, inc) if not i],
                "thresholds_rad": {n: float(t) for n, t, i in zip(self.joint_names, self.thresholds_rad, inc) if i}}


@dataclass(frozen=True)
class AlignmentStatus:
    passed: bool
    held_s: float
    reason: str
    deviations_rad: np.ndarray
    thresholds_rad: np.ndarray
    blocking: tuple[str, ...]
    worst_joint: str | None
    worst_dev_rad: float
    joint_names: tuple[str, ...] = ()

    def summary(self, digits: int = 3, max_joints: int = 8) -> dict:
        """JSON-friendly digest for the event log / diagnostics: blocking joints with deviation and threshold."""
        names = self.joint_names
        dev = {}
        for j in self.blocking[:max_joints]:
            i = names.index(j)
            dev[j] = [round(float(self.deviations_rad[i]), digits), round(float(self.thresholds_rad[i]), digits)]
        return {"passed": self.passed, "reason": self.reason,
                "held_s": None if not math.isfinite(self.held_s) else round(self.held_s, 3),
                "worst_joint": self.worst_joint,
                "worst_dev_rad": None if not math.isfinite(self.worst_dev_rad) else round(self.worst_dev_rad, digits),
                "n_blocking": len(self.blocking), "blocking_dev_thr_rad": dev}


def _status(cfg: AlignmentConfig, *, passed: bool, held_s: float, reason: str, dev: np.ndarray) -> AlignmentStatus:
    inc = cfg.included
    finite = np.isfinite(dev)
    blocking_idx = np.flatnonzero(inc & finite & (dev >= cfg.thresholds_rad))
    blocking_idx = blocking_idx[np.argsort(-(dev[blocking_idx] - cfg.thresholds_rad[blocking_idx]), kind="stable")]
    if np.any(inc & finite):
        masked = np.where(inc & finite, dev, -np.inf)
        w = int(np.argmax(masked))
        worst, worst_dev = cfg.joint_names[w], float(dev[w])
    else:
        worst, worst_dev = None, math.nan
    return AlignmentStatus(passed=passed, held_s=held_s, reason=reason, deviations_rad=dev,
                           thresholds_rad=cfg.thresholds_rad,
                           blocking=tuple(cfg.joint_names[i] for i in blocking_idx), worst_joint=worst,
                           worst_dev_rad=worst_dev, joint_names=cfg.joint_names)


def joint_condition(cfg: AlignmentConfig, q_ref: np.ndarray, q_meas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised per-sample test. q_ref (T, n) or (n,), q_meas broadcastable. Returns (deviations (T, n) with NaN
    where non-finite, ok (T,) = all included joints finite and strictly below their thresholds)."""
    dev = np.abs(np.asarray(q_ref, dtype=np.float64) - np.asarray(q_meas, dtype=np.float64))
    if dev.shape[-1] != len(cfg.joint_names):
        raise ValueError(f"expected {len(cfg.joint_names)} joints, got shape {dev.shape}")
    inc = cfg.included
    finite = np.isfinite(dev)
    ok = np.all(finite[..., inc], axis=-1) & np.all(np.where(finite, dev, np.inf)[..., inc] < cfg.thresholds_rad[inc],
                                                     axis=-1)
    return np.where(finite, dev, np.nan), ok


class PoseAlignmentGate:
    """Stateful gate (see the module docstring). Not thread-safe on its own; the controller calls it under its lock."""

    def __init__(self, cfg: AlignmentConfig) -> None:
        self.cfg = cfg
        n = len(cfg.joint_names)
        self._nan = np.full(n, np.nan)
        self.n_gap_resets = 0
        self._last_t: float | None = None
        self.reset()

    def reset(self) -> None:
        """Forget the hold (called whenever the controller leaves STANCE); the time order is kept across resets."""
        self._t_start: float | None = None
        self._t_prev_update: float | None = None
        self.status = _status(self.cfg, passed=False, held_s=math.nan, reason="not_trackable", dev=self._nan)

    def update(self, t_s: float, q_ref: np.ndarray, q_meas: np.ndarray, trackable: bool) -> AlignmentStatus:
        t_s = float(t_s)
        if not math.isfinite(t_s):
            raise ValueError("t_s must be finite")
        if self._last_t is not None and not t_s > self._last_t:
            raise ValueError("t_s must be strictly increasing")
        self._last_t = t_s
        n = len(self.cfg.joint_names)
        q_ref = np.asarray(q_ref, dtype=np.float64)
        q_meas = np.asarray(q_meas, dtype=np.float64)
        if q_ref.shape != (n,) or q_meas.shape != (n,):
            raise ValueError(f"q_ref and q_meas must have shape ({n},)")
        if self._t_prev_update is not None and t_s - self._t_prev_update > self.cfg.max_update_gap_s:
            if self._t_start is not None:
                self.n_gap_resets += 1
            self._t_start = None                              # the hold was not observed continuously
        self._t_prev_update = t_s
        if not self.cfg.enabled:
            self.status = _status(self.cfg, passed=bool(trackable), held_s=math.nan, reason="disabled",
                                  dev=self._nan)
            return self.status
        if not trackable:
            self._t_start = None
            self.status = _status(self.cfg, passed=False, held_s=math.nan, reason="not_trackable", dev=self._nan)
            return self.status
        dev, ok = joint_condition(self.cfg, q_ref, q_meas)
        finite_inc = bool(np.all(np.isfinite(dev[self.cfg.included])))
        if not ok:
            self._t_start = None
            self.status = _status(self.cfg, passed=False, held_s=math.nan,
                                  reason="deviation" if finite_inc else "nonfinite", dev=dev)
            return self.status
        if self._t_start is None:
            self._t_start = t_s
        held = t_s - self._t_start
        passed = held >= self.cfg.hold_s - _EPS_S
        self.status = _status(self.cfg, passed=passed, held_s=held, reason="aligned" if passed else "holding",
                              dev=dev)
        return self.status


def evaluate_series(cfg: AlignmentConfig, t_s: np.ndarray, q_ref: np.ndarray, q_meas: np.ndarray,
                    trackable: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised equivalent of feeding PoseAlignmentGate.update with the series (offline evaluation only).

    t_s (T,) strictly increasing; q_ref (T, n); q_meas (T, n) or (n,); trackable (T,) bool.
    Returns condition (T,), held_s (T,) (NaN where the condition is false), passed (T,), deviations (T, n).
    """
    t = np.asarray(t_s, dtype=np.float64)
    if t.ndim != 1 or (t.size > 1 and np.any(np.diff(t) <= 0.0)):
        raise ValueError("t_s must be 1-D and strictly increasing")
    trk = np.asarray(trackable, dtype=bool)
    dev, ok = joint_condition(cfg, q_ref, q_meas)
    if dev.ndim != 2 or dev.shape[0] != t.size or trk.shape != t.shape:
        raise ValueError("q_ref must be (T, n) and trackable (T,) with T = len(t_s)")
    if not cfg.enabled:
        return {"condition": trk.copy(), "held_s": np.full(t.size, np.nan), "passed": trk.copy(),
                "deviations": np.where(trk[:, None], dev, np.nan)}
    cond = trk & ok
    gap = np.zeros(t.size, dtype=bool)
    gap[1:] = np.diff(t) > cfg.max_update_gap_s
    prev = np.zeros(t.size, dtype=bool)
    prev[1:] = cond[:-1]
    idx = np.arange(t.size)
    start = np.where(cond & (~prev | gap), idx, -1)
    start = np.maximum.accumulate(start) if t.size else start
    held = np.where(cond & (start >= 0), t - t[np.clip(start, 0, None)], np.nan)
    passed = cond & (held >= cfg.hold_s - _EPS_S)
    return {"condition": cond, "held_s": held, "passed": passed, "deviations": np.where(trk[:, None], dev, np.nan)}
