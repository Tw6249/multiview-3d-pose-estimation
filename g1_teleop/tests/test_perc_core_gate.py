"""Ported from tests/test_realtime_reference_gate.py (git 97c45ce + working tree 2026-11-11). Changes: the
HumanFrameGate cases (valid frames / input untouched, segment and hip outliers, speed vs the last accepted frame,
implausible calibration, standing-only calibration samples, feet off floor / lost too long, time errors) are adapted to
the self-calibrating gate and its tracking_state; the LossFallback tests are not ported (not part of perception); new:
the real logged operator, tracking_state labels, the not-OK streak counter, config validation.

perception_3d/gate.py tests (synthetic poses and recorded live-log skeletons)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS
from g1_teleop.eval.datasets import iter_live_frame_log
from g1_teleop.perception_3d.gate import HumanFrameGate
from g1_teleop.perception_3d.synthetic import synthesize_human_27_pose

from .conftest import require_asset

CFG = load_config("perception_3d")["gate"]
VIEWS = np.full(NUM_KEYPOINTS, 4)
REPROJ = np.full(NUM_KEYPOINTS, 2.0)
DT = 1.0 / 30.0


def _inspect(g, p, t, n_views=VIEWS, reproj=REPROJ, valid=None):
    if valid is None:
        valid = np.all(np.isfinite(p), axis=1)
    return g.inspect(p, valid, n_views, reproj, t)


def _calibrated(pose=None, t0=0.0):
    """Gate fed with a standing pose until its calibration completes; returns (gate, next time)."""
    pose = synthesize_human_27_pose() if pose is None else pose
    g = HumanFrameGate(CFG)
    t = t0
    for _ in range(200):
        r = _inspect(g, pose, t)
        t += DT
        if r.calibration_event == "complete":
            return g, t
    raise AssertionError("calibration never completed")


def test_standing_calibration_sequence_is_sampled_then_tracking_is_ok():
    g = HumanFrameGate(CFG)
    pose = synthesize_human_27_pose()
    events = []
    for k in range(40):
        r = _inspect(g, pose, k * DT)
        if r.phase == "calibrating":
            assert r.calibration_sample and r.tracking_state == "DEGRADED" and "calibrating" in r.reasons
            assert not r.accepted
            events.append(r.calibration_event)
        else:
            assert r.tracking_state == "OK" and r.accepted and r.reasons == ()
    # completes at the first frame with >= min_calibration_samples samples spanning >= calibration_s
    n_cal = len(events)
    assert events[-1] == "complete" and all(e is None for e in events[:-1])
    assert n_cal >= CFG["min_calibration_samples"] and (n_cal - 1) * DT >= CFG["calibration_s"] - 1e-9
    assert (n_cal - 2) * DT < CFG["calibration_s"]
    ref = g.reference
    assert ref["hip_height"] == pytest.approx(0.5 * (pose[KP["left_hip"], 2] + pose[KP["right_hip"], 2]))
    assert set(ref) >= {"hip_height", "torso", "hip_width", "shoulder_width", "left_thigh", "right_shank"}


def test_real_logged_operator_calibrates_and_is_tracked():
    """Live log 2026-11-11 (standing operator; points = old S3 kalman output, view counts = old S2 counts which were
    clamped to >= 2, so this checks plausibility, not the DEGRADED support rule). Measured over frames 8100-19000:
    calibration after 17 frames, then 10883 / 10883 frames OK."""
    require_asset("live_frames_dqzero")
    g = HumanFrameGate(CFG)
    states, done_at = [], None
    for fr in iter_live_frame_log("live_frames_dqzero", start=8100, stop=9600):
        sk = fr.skeleton
        r = g.inspect(sk.points_m, sk.valid, sk.n_views, sk.reproj_px, sk.t_capture_s)
        if r.calibration_event == "complete":
            done_at = len(states)
        states.append(r.tracking_state)
    assert done_at is not None and done_at < 60
    after = np.array(states[done_at + 1:])
    assert np.mean(after == "OK") > 0.98
    assert 1.0 > g.reference["hip_height"] > 0.75


def test_bone_length_outliers_are_rejected_and_points_untouched():
    g, t = _calibrated()
    pose = synthesize_human_27_pose()
    assert _inspect(g, pose, t).tracking_state == "OK"
    bad = pose.copy()
    bad[KP["left_knee"]] += [0.0, 0.0, -0.6]
    snap = bad.copy()
    r = _inspect(g, bad, t + DT)
    assert "left_thigh_length_outlier" in r.reasons and "left_shank_length_outlier" in r.reasons
    assert r.tracking_state == "DEGRADED" and not r.accepted
    assert np.array_equal(bad, snap)
    short = pose.copy()
    short[KP["right_shoulder"]] = 0.5 * (pose[KP["left_shoulder"]] + pose[KP["right_shoulder"]])   # width x 0.5
    r = _inspect(g, short, t + 2 * DT)
    assert "shoulder_width_length_outlier" in r.reasons and r.tracking_state == "DEGRADED"
    assert _inspect(g, pose, t + 3 * DT).tracking_state == "OK"


def test_hip_height_feet_and_trunk_support_checks():
    g, t = _calibrated()
    high = synthesize_human_27_pose(root_z_offset_m=0.6)
    r = _inspect(g, high, t + 1.0)
    assert "hip_height_outlier" in r.reasons and "feet_off_floor" in r.reasons and r.tracking_state == "DEGRADED"
    pose = synthesize_human_27_pose()
    one_view = VIEWS.copy()
    one_view[KP["left_hip"]] = 1
    r = _inspect(g, pose, t + 2.0, n_views=one_view)
    assert "trunk_few_views" in r.reasons and not r.accepted
    big_err = REPROJ.copy()
    big_err[KP["right_shoulder"]] = 30.0
    r = _inspect(g, pose, t + 2.1, reproj=big_err)
    assert "trunk_reprojection_outlier" in r.reasons and r.tracking_state == "DEGRADED"
    squat = synthesize_human_27_pose(squat_depth_m=0.15)
    assert _inspect(g, squat, t + 2.2).tracking_state == "OK"


def test_speed_is_measured_against_the_last_accepted_frame():
    g, t = _calibrated()
    pose = synthesize_human_27_pose()
    assert _inspect(g, pose, t).accepted
    walk = synthesize_human_27_pose(root_xy_m=np.array([0.04, 0.0]))
    assert _inspect(g, walk, t + DT).accepted                                     # 1.2 m/s
    jump = synthesize_human_27_pose(root_xy_m=np.array([0.6, 0.0]))
    r = _inspect(g, jump, t + 2 * DT)
    assert "hip_horizontal_speed_outlier" in r.reasons and r.diagnostics["hip_speed_xy_m_s"] > 4.0
    assert "hip_horizontal_speed_outlier" in _inspect(g, jump, t + 3 * DT).reasons   # still vs the accepted frame
    assert _inspect(g, jump, t + DT + 0.6).accepted                               # gap > 0.5 s: re-acquired
    drop = synthesize_human_27_pose(root_xy_m=np.array([0.6, 0.0]), squat_depth_m=0.2)
    assert "hip_vertical_speed_outlier" in _inspect(g, drop, t + DT + 0.6 + DT).reasons


def test_tracking_state_labels():
    pose = synthesize_human_27_pose()
    g = HumanFrameGate(CFG)
    no_trunk = pose.copy()
    no_trunk[KP["right_hip"]] = np.nan
    r = _inspect(g, no_trunk, 0.0)
    assert r.tracking_state == "LOST" and "trunk_missing" in r.reasons and r.phase == "calibrating"
    g, t = _calibrated(pose, t0=1.0)
    assert _inspect(g, pose, t).tracking_state == "OK"
    r = _inspect(g, no_trunk, t + DT)
    assert r.tracking_state == "LOST" and r.reasons == ("trunk_missing",)
    low = VIEWS.copy()
    low[KP["left_knee"]] = 1
    r = _inspect(g, pose, t + 2 * DT, n_views=low)
    assert r.tracking_state == "DEGRADED" and r.accepted and r.low_support == ("left_knee",)
    assert "core_low_support" in r.reasons
    held = VIEWS.copy()
    held[KP["right_ankle"]] = 0                  # a point only held by the filter is not supported this bundle
    assert _inspect(g, pose, t + 3 * DT, n_views=held).tracking_state == "DEGRADED"
    no_wrist = pose.copy()
    no_wrist[KP["left_wrist"]] = np.nan          # not a core joint
    nv = VIEWS.copy()
    nv[KP["left_wrist"]] = 0
    assert _inspect(g, no_wrist, t + 4 * DT, n_views=nv).tracking_state == "OK"
    hidden = pose.copy()                         # numbers present but flagged invalid -> unknown for the gate
    valid = np.ones(NUM_KEYPOINTS, bool)
    valid[KP["left_shoulder"]] = False
    assert _inspect(g, hidden, t + 5 * DT, valid=valid).tracking_state == "LOST"


def test_not_ok_streak_counter_for_the_five_frame_rule():
    pose = synthesize_human_27_pose()
    g = HumanFrameGate(CFG)
    r = _inspect(g, pose, 0.0)
    assert r.consecutive_not_ok == 1 and math.isinf(r.not_ok_for_s)          # never OK yet
    g, t = _calibrated(pose, t0=1.0)
    r = _inspect(g, pose, t)
    assert r.tracking_state == "OK" and r.consecutive_not_ok == 0 and r.not_ok_for_s == 0.0
    t_ok = t
    low = VIEWS.copy()
    low[KP["right_knee"]] = 1
    no_trunk = pose.copy()
    no_trunk[KP["left_shoulder"]] = np.nan
    for k in range(1, 7):
        t += DT
        r = _inspect(g, no_trunk if k == 3 else pose, t, n_views=low)
        assert r.tracking_state in ("DEGRADED", "LOST") and r.consecutive_not_ok == k
        assert r.not_ok_for_s == pytest.approx(t - t_ok)
    assert r.consecutive_not_ok >= 5                                            # a consumer's 5-frame rule fires
    r = _inspect(g, pose, t + DT)
    assert r.tracking_state == "OK" and r.consecutive_not_ok == 0


def test_lost_too_long_restarts_calibration_on_the_same_frame():
    pose = synthesize_human_27_pose()
    g, t = _calibrated(pose)
    assert _inspect(g, pose, t).accepted
    no_trunk = pose.copy()
    no_trunk[KP["left_hip"]] = np.nan
    t_acc = t
    while t - t_acc <= CFG["recalibrate_after_lost_s"]:
        t += 0.1
        r = _inspect(g, no_trunk, t)
        if t - t_acc <= CFG["recalibrate_after_lost_s"]:
            assert r.tracking_state == "LOST" and r.calibration_event is None
    assert r.calibration_event == "dropped_lost_too_long" and "lost_too_long" in r.reasons
    assert r.phase == "calibrating" and not g.calibrated
    r = _inspect(g, pose, t + 0.1)
    assert r.calibration_sample and r.tracking_state == "DEGRADED"


def test_implausible_calibration_restarts_and_then_succeeds():
    tall = synthesize_human_27_pose(height_m=3.0)          # standing hip 1.53 m, outside [0.6, 1.2]
    g = HumanFrameGate(CFG)
    t, ev = 0.0, None
    for _ in range(40):
        r = _inspect(g, tall, t)
        t += DT
        if r.calibration_event:
            ev = r
            break
    assert ev.calibration_event == "restarted_implausible" and "calibration_implausible_hip_height" in ev.reasons
    assert not g.calibrated
    pose = synthesize_human_27_pose()
    for _ in range(40):
        r = _inspect(g, pose, t)
        t += DT
        if r.calibration_event == "complete":
            break
    assert g.calibrated and _inspect(g, pose, t).tracking_state == "OK"


def test_calibration_only_samples_a_standing_supported_person():
    g = HumanFrameGate(CFG)
    floating = synthesize_human_27_pose(root_z_offset_m=0.5)
    r = _inspect(g, floating, 0.0)
    assert not r.calibration_sample and "ankles_not_on_floor" in r.reasons
    squat = synthesize_human_27_pose(squat_depth_m=0.25)
    r = _inspect(g, squat, 0.1)
    assert not r.calibration_sample and "hip_height_vs_leg_length" in r.reasons
    lame = synthesize_human_27_pose()
    lame[KP["left_ankle"], 2] += 0.2                       # left leg ~24 % shorter (ankle 0.2 m higher)
    r = _inspect(g, lame, 0.2)
    assert not r.calibration_sample and "leg_asymmetry" in r.reasons
    pose = synthesize_human_27_pose()
    r = _inspect(g, pose, 0.3, n_views=np.full(NUM_KEYPOINTS, 1))
    assert not r.calibration_sample and "trunk_few_views" in r.reasons
    knee_missing = pose.copy()
    knee_missing[KP["left_knee"]] = np.nan
    r = _inspect(g, knee_missing, 0.4)
    assert not r.calibration_sample and "body_incomplete" in r.reasons
    assert _inspect(g, pose, 0.5).calibration_sample


def test_inputs_are_never_modified():
    g, t = _calibrated()
    pose = synthesize_human_27_pose()
    pose[KP["left_wrist"]] = np.nan
    valid = np.all(np.isfinite(pose), axis=1)
    nv = VIEWS.copy()
    nv[KP["left_wrist"]] = 0
    rp = REPROJ.copy()
    rp[KP["left_wrist"]] = np.nan
    snaps = [a.copy() for a in (pose, valid, nv, rp)]
    for k in range(3):
        g.inspect(pose, valid, nv, rp, t + k * DT)
    for a, s in zip((pose, valid, nv, rp), snaps):
        assert np.array_equal(a, s, equal_nan=True)


def test_time_shape_and_config_errors():
    g = HumanFrameGate(CFG)
    pose = synthesize_human_27_pose()
    _inspect(g, pose, 0.1)
    with pytest.raises(ValueError):
        _inspect(g, pose, 0.1)
    with pytest.raises(ValueError):
        g.inspect(pose[:5], np.ones(5, bool), VIEWS[:5], REPROJ[:5], 0.2)
    with pytest.raises(ValueError):
        _inspect(g, pose, float("inf"))
    bad = dict(CFG)
    bad["length_ratio_max"] = 0.9
    with pytest.raises(ValueError):
        HumanFrameGate(bad)
    bad = dict(CFG)
    bad["min_core_views"] = 1
    with pytest.raises(ValueError):
        HumanFrameGate(bad)
    typo = dict(CFG)
    typo["min_trunk_view"] = 2
    with pytest.raises(ValueError):
        HumanFrameGate(typo)


def test_gate_rejects_cross_person_giant_and_out_of_workspace_calibration():
    """Dec 4 post-mortem regression: cross-person mixed shoulders (3.5-4.2 m) and out-of-rig background detections
    must never complete perception-gate calibration."""
    g = HumanFrameGate(CFG)
    base = synthesize_human_27_pose()
    giant = base.copy()
    giant[KP["right_shoulder"]] += [3.5, 0.0, 0.0]  # 3.8 m shoulder width, ~2.0 m torso
    for k in range(35):
        r = _inspect(g, giant, k * DT)
        assert not r.calibration_sample and not g.calibrated
        assert "shoulder_width_implausible" in r.reasons or "torso_length_implausible" in r.reasons

    outside = synthesize_human_27_pose(root_xy_m=np.array([-2.5, -3.5]))  # radius 4.3 m > 3.0 m workspace
    r_out = _inspect(g, outside, 2.0)
    assert not r_out.calibration_sample and "calibration_outside_workspace" in r_out.reasons

    # Moderately out-of-range shoulder width (0.80 m, < 2x hi) triggers implausible restart at finalization
    wide = base.copy()
    wide[KP["left_shoulder"], 1] += 0.25
    wide[KP["right_shoulder"], 1] -= 0.25  # ~0.86 m > 0.65 m
    ev = None
    for k in range(40):
        r = _inspect(g, wide, 3.0 + k * DT)
        if r.calibration_event:
            ev = r
            break
    assert ev is not None and ev.calibration_event == "restarted_implausible"
    assert "calibration_implausible_shoulder_width" in ev.reasons and not g.calibrated
