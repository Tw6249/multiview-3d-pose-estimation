"""wbc_core: pose-alignment gate (重构方案 §5.3 POSE_ALIGNMENT): default = plan values, pass / fail / hold-time cases,
strict threshold, restarts (bad tick, not trackable, update gap), group / joint thresholds, exclusions, blocking
report, vectorised series == stepwise gate."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.alignment import AlignmentConfig, PoseAlignmentGate, evaluate_series

SPEC = load_robot_spec()
CFG = load_config("wbc_controller")
STANCE = SPEC.default_stance.copy()
DT = 0.02


def _gate(**overrides) -> PoseAlignmentGate:
    return PoseAlignmentGate(AlignmentConfig.from_dict({**CFG["pose_alignment"], **overrides}, SPEC))


def _ref(**offsets) -> np.ndarray:
    q = STANCE.copy()
    for name, v in offsets.items():
        q[SPEC.index(name)] += v
    return q


def _feed(gate, q_ref, n, t0=0.0, trackable=True, dt=DT):
    out = []
    for k in range(n):
        out.append(gate.update(t0 + k * dt, q_ref, STANCE, trackable))
    return out


def test_default_config_is_the_plan_value():
    pa = CFG["pose_alignment"]
    assert pa["max_abs_dev_rad"] == 0.25 and pa["hold_s"] == 1.0 and pa["enabled"] is True
    assert pa["exclude_groups"] == ["left_wrist", "right_wrist"] and not pa["exclude_joints"]
    assert pa["group_max_abs_dev_rad"] == {"left_leg": 0.35, "right_leg": 0.35, "left_arm": 0.5, "right_arm": 0.5}
    assert pa["joint_max_abs_dev_rad"] == {
        "left_hip_yaw_joint": 0.55, "right_hip_yaw_joint": 0.55,
        "left_shoulder_yaw_joint": 0.95, "right_shoulder_yaw_joint": 0.95,
    }
    cfg = AlignmentConfig.from_dict(pa, SPEC)
    assert int(cfg.included.sum()) == 23 and cfg.hold_s == 1.0
    assert cfg.thresholds_rad[SPEC.index("waist_yaw_joint")] == 0.25
    assert cfg.thresholds_rad[SPEC.index("left_knee_joint")] == 0.35
    assert cfg.thresholds_rad[SPEC.index("left_hip_yaw_joint")] == 0.55
    assert cfg.thresholds_rad[SPEC.index("left_elbow_joint")] == 0.5
    assert cfg.thresholds_rad[SPEC.index("left_shoulder_yaw_joint")] == 0.95
    assert cfg.thresholds_rad[SPEC.index("left_wrist_pitch_joint")] == np.inf


def test_passes_exactly_after_hold_time():
    gate = _gate()
    st = _feed(gate, _ref(left_knee_joint=0.2, right_elbow_joint=-0.24), 51)
    assert [s.passed for s in st[:50]] == [False] * 50            # 0.00 .. 0.98 s held
    assert st[49].reason == "holding" and math.isclose(st[49].held_s, 0.98, abs_tol=1e-9)
    assert st[50].passed and st[50].reason == "aligned" and math.isclose(st[50].held_s, 1.0, abs_tol=1e-9)
    assert st[50].worst_joint == "right_elbow_joint" and math.isclose(st[50].worst_dev_rad, 0.24, abs_tol=1e-12)
    assert st[50].blocking == ()


def test_fails_above_threshold_and_threshold_is_strict():
    gate = _gate()
    st = _feed(gate, _ref(left_knee_joint=0.36, left_hip_yaw_joint=0.6), 100)
    assert not any(s.passed for s in st) and st[-1].reason == "deviation"
    assert st[-1].blocking == ("left_hip_yaw_joint", "left_knee_joint")      # worst first
    assert math.isnan(st[-1].held_s)
    summary = st[-1].summary()
    json.dumps(summary)
    assert summary["blocking_dev_thr_rad"]["left_hip_yaw_joint"] == [0.6, 0.55] and summary["n_blocking"] == 2
    gate2 = _gate()
    q = STANCE.copy()
    q[SPEC.index("waist_yaw_joint")] = 0.25                                   # exactly the threshold: blocks
    assert not any(s.passed for s in _feed(gate2, q, 60))


def test_hold_restarts_after_bad_tick_untrackable_tick_and_update_gap():
    good = _ref(left_knee_joint=0.1)
    bad = _ref(left_knee_joint=0.4)
    gate = _gate()
    _feed(gate, good, 40)                                         # 0.78 s held
    gate.update(40 * DT, bad, STANCE, True)                       # one bad tick
    st = _feed(gate, good, 51, t0=41 * DT)
    assert not st[49].passed and st[50].passed                    # a full hold_s again after the bad tick
    gate = _gate()
    _feed(gate, good, 45)
    assert gate.update(45 * DT, good, STANCE, False).reason == "not_trackable"
    st = _feed(gate, good, 51, t0=46 * DT)
    assert not st[49].passed and st[50].passed
    gate = _gate()
    _feed(gate, good, 45)                                         # held 0.88 s, then 0.2 s without updates
    st = _feed(gate, good, 51, t0=44 * DT + 0.2)
    assert not st[49].passed and st[50].passed and gate.n_gap_resets == 1


def test_nonfinite_never_passes():
    gate = _gate()
    q = STANCE.copy()
    q[3] = np.nan
    st = _feed(gate, q, 60)
    assert not any(s.passed for s in st) and st[-1].reason == "nonfinite"


def test_group_and_joint_overrides_and_exclusions():
    q = _ref(left_knee_joint=0.4, right_knee_joint=0.4, left_wrist_pitch_joint=1.0)
    assert not any(s.passed for s in _feed(_gate(), q, 60))
    gate = _gate(group_max_abs_dev_rad={"left_leg": 0.5, "right_leg": 0.5}, exclude_groups=["left_wrist"])
    assert gate.cfg.thresholds_rad[SPEC.index("left_wrist_pitch_joint")] == np.inf
    assert _feed(gate, q, 51)[-1].passed
    gate = _gate(group_max_abs_dev_rad={"left_leg": 0.5, "right_leg": 0.5}, joint_max_abs_dev_rad={
        "left_knee_joint": 0.3}, exclude_groups=[], exclude_joints=["left_wrist_pitch_joint"])  # joint wins over group
    st = _feed(gate, q, 60)
    assert not any(s.passed for s in st) and st[-1].blocking == ("left_knee_joint",)
    for bad in ({"group_max_abs_dev_rad": {"tail": 0.3}}, {"exclude_joints": ["not_a_joint"]},
                {"joint_max_abs_dev_rad": {"left_knee_joint": 0.0}}, {"max_abs_dev_rad": float("nan")},
                {"exclude_groups": list(SPEC.groups)}, {"hold_s": -1.0}, {"max_update_gap_s": 0.0}):
        with pytest.raises(ValueError):
            AlignmentConfig.from_dict({**CFG["pose_alignment"], **bad}, SPEC)


def test_hold_zero_and_disabled_gate():
    gate = _gate(hold_s=0.0)
    assert gate.update(0.0, STANCE, STANCE, True).passed
    off = _gate(enabled=False)
    assert off.update(0.0, _ref(left_knee_joint=2.0), STANCE, True).passed
    assert not off.update(0.02, STANCE, STANCE, False).passed


def test_time_and_shape_errors():
    gate = _gate()
    gate.update(1.0, STANCE, STANCE, True)
    with pytest.raises(ValueError):
        gate.update(1.0, STANCE, STANCE, True)
    with pytest.raises(ValueError):
        gate.update(2.0, STANCE[:28], STANCE, True)


def test_vectorised_series_equals_stepwise_gate():
    rng = np.random.default_rng(11)
    cfg = AlignmentConfig.from_dict({**CFG["pose_alignment"], "hold_s": 0.3}, SPEC)
    n = 600
    dt = np.full(n, DT)
    dt[rng.choice(n, 8, replace=False)] = 0.15                   # update gaps > max_update_gap_s
    t = np.cumsum(dt)
    q_ref = STANCE + rng.normal(0.0, 0.07, size=(n, 29))
    q_ref[rng.choice(n, 5, replace=False), 4] = np.nan
    trackable = rng.random(n) > 0.05
    series = evaluate_series(cfg, t, q_ref, STANCE, trackable)
    gate = PoseAlignmentGate(cfg)
    stepwise = [gate.update(t[k], q_ref[k], STANCE, bool(trackable[k])) for k in range(n)]
    assert np.array_equal(series["passed"], [s.passed for s in stepwise])
    held = np.array([s.held_s for s in stepwise])
    assert np.allclose(series["held_s"], held, equal_nan=True)
    assert series["passed"].any() and not series["passed"].all()
