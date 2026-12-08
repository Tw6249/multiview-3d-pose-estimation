"""Operator calibration (retargeting/operator_calibration.py): standing detection, medians, scale, floor offset, explicit
states, restarts and the calibrated-body frame checks. numpy only (vision and robot runtimes)."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.keypoints import KP
from g1_teleop.retargeting.operator_calibration import OperatorCalibration

from .test_retarget_synthetic_pose import human_pose, skeleton

ROBOT_LEG = 0.6366          # robot thigh + shank (m), only a scale numerator here
FPS = 30.0


def _cal(**over):
    cfg = load_config("retarget_keypoint_ik")
    c = copy.deepcopy(cfg["operator_calibration"])
    c.update(over)
    return OperatorCalibration(c, copy.deepcopy(cfg["frame_plausibility"]), ROBOT_LEG)


def _feed(cal, points, t0=0.0, n=None, **kw):
    pts = [points] * n if n is not None else list(points)
    return [cal.observe(skeleton(p, t0 + k / FPS, seq=k, **kw)) for k, p in enumerate(pts)]


def test_standing_frames_calibrate_with_medians_scale_and_floor_offset():
    cal = _cal()
    p = human_pose()
    p[:, 2] += 0.03                                   # soles 3 cm above the floor (keypoints are not the sole surface)
    obs = _feed(cal, p, n=20)
    states = [o.state for o in obs]
    assert states[0] == "collecting" and "calibrated" in states and all(o.sample_accepted for o in obs[:16])
    k = states.index("calibrated")
    assert obs[k].just_calibrated and k == 15             # 0.5 s after the first sample at 30 Hz
    assert all(o.frame_accepted for o in obs[k + 1:])
    r = cal.result
    thigh = np.linalg.norm(p[KP["left_knee"]] - p[KP["left_hip"]])
    shank = np.linalg.norm(p[KP["left_ankle"]] - p[KP["left_knee"]])
    assert math.isclose(r.human_leg_length_m, thigh + shank, rel_tol=1e-9)
    assert math.isclose(r.scale, ROBOT_LEG / (thigh + shank), rel_tol=1e-9)
    assert math.isclose(r.floor_offset_m, 0.03, abs_tol=2e-5)       # synthetic soles sit 1e-5 m above z = 0
    assert math.isclose(r.standing_hip_height_m, 0.5 * (p[KP["left_hip"], 2] + p[KP["right_hip"], 2]))
    assert r.n_samples == 16 and r.segment_sample_counts["left_upper_arm"] == 16
    assert math.isclose(r.segment_lengths_m["left_forearm"], 0.26, abs_tol=1e-9)


@pytest.mark.parametrize("variant, reason", [
    ("deep_squat", "hip_height_vs_leg_length"),
    ("jump", "ankles_not_on_floor"),
    ("one_leg_bent", "leg_asymmetry"),
    ("trunk_one_view", "trunk_few_views"),
    ("trunk_bad_reprojection", "trunk_reprojection_outlier"),
    ("knee_missing", "body_incomplete"),
])
def test_non_standing_frames_are_not_samples(variant, reason):
    cal = _cal()
    kw = {}
    p = human_pose()
    if variant == "deep_squat":
        p = human_pose(squat_depth_m=0.45)
    elif variant == "jump":
        p = human_pose(root_z_offset_m=0.4)
    elif variant == "one_leg_bent":                    # left shank 45 % shorter: leg ratio 0.78 < 0.8
        p[KP["left_ankle"]] = p[KP["left_knee"]] + 0.55 * (p[KP["left_ankle"]] - p[KP["left_knee"]])
    elif variant == "trunk_one_view":
        kw = {"n_views": 1}
    elif variant == "trunk_bad_reprojection":
        kw = {"reproj_px": 12.0}
    elif variant == "knee_missing":
        p[KP["right_knee"]] = np.nan
    o = cal.observe(skeleton(p, 0.1, **kw))
    assert not o.sample_accepted and reason in o.reasons and o.state == "waiting" and not o.calibrated


def test_implausible_height_restarts_and_sample_gap_restarts_collection():
    cal = _cal()
    obs = _feed(cal, human_pose(height_m=0.9), n=20)       # child-size: standing hip height about 0.46 m
    assert cal.result is None and cal.n_restarts >= 1
    assert any(o.recalibrated == "calibration_implausible_hip_height" for o in obs)
    assert obs[-1].state == "collecting"
    cal = _cal()
    p = human_pose()
    _feed(cal, p, n=5)                                     # 5 samples, then the operator leaves
    later = [cal.observe(skeleton(p, 10.0 + k / FPS, seq=100 + k)) for k in range(16)]
    assert cal.n_gap_restarts == 1
    assert [o.just_calibrated for o in later].index(True) == 15      # a full new window, not 5 old + 11 new
    assert cal.result.t_start_s == pytest.approx(10.0)


def test_loss_longer_than_limit_recalibrates():
    cal = _cal()
    p = human_pose()
    _feed(cal, p, n=20)
    assert cal.state == "calibrated"
    lost = p.copy()
    lost[KP["left_hip"]] = np.nan
    t = 20 / FPS
    o = None
    for k in range(int(3.2 * FPS)):
        o = cal.observe(skeleton(lost, t + k / FPS))
        if o.recalibrated:
            break
        assert o.calibrated and not o.frame_accepted and "trunk_missing" in o.reasons
    assert o.recalibrated == "lost_too_long" and cal.result is None and cal.state == "waiting"
    back = cal.observe(skeleton(p, t + 4.0))
    assert back.sample_accepted and back.state == "collecting"


def test_calibrated_body_checks_reject_outliers():
    cal = _cal()
    p = human_pose()
    _feed(cal, p, n=20)
    t = 1.0
    long_thigh = p.copy()
    long_thigh[KP["left_knee"]] += [0.0, 0.0, -0.35]
    o = cal.observe(skeleton(long_thigh, t))
    assert not o.frame_accepted and "left_thigh_length_outlier" in o.reasons
    assert cal.observe(skeleton(p, t + 1 / FPS)).frame_accepted
    jump = p.copy()
    jump[:, 0] += 0.5                                       # 0.5 m in one frame = 15 m/s
    o = cal.observe(skeleton(jump, t + 2 / FPS))
    assert not o.frame_accepted and "hip_horizontal_speed_outlier" in o.reasons
    flying = p.copy()
    flying[:, 2] += 0.6
    o = cal.observe(skeleton(flying, t + 30 / FPS))         # > speed_check_max_gap_s after the last accepted frame
    assert not o.frame_accepted and "feet_off_floor" in o.reasons and "hip_height_outlier" in o.reasons
    o = cal.observe(skeleton(p, t + 31 / FPS, n_views=1))
    assert not o.frame_accepted and "trunk_few_views" in o.reasons


def test_time_must_increase_and_config_is_checked():
    cal = _cal()
    cal.observe(skeleton(human_pose(), 1.0))
    with pytest.raises(ValueError):
        cal.observe(skeleton(human_pose(), 1.0))
    with pytest.raises(ValueError):
        _cal(min_calibration_samples=2)


def _views(**few):
    """(27,) supporting views: 3 everywhere, `name=n` overrides."""
    nv = np.full(27, 3, dtype=np.int64)
    for name, n in few.items():
        nv[KP[name]] = n
    return nv


def test_two_view_points_never_enter_the_calibration_and_do_not_reject_a_frame():
    """min_point_views (2026-11-12): a point with fewer views is unobserved for every measurement. A standing frame with a
    2-view knee is not a sample; a 2-view forearm does not enter the forearm median; after calibration a 2-view knee
    35 cm off does not reject the frame (the retargeter holds that leg instead), a 3-view one does."""
    cal = _cal()
    p = human_pose()
    o = cal.observe(skeleton(p, 0.0, n_views=_views(left_knee=2)))
    assert not o.sample_accepted and "legs_few_views" in o.reasons
    long_fore = p.copy()
    long_fore[KP["left_wrist"]] = p[KP["left_elbow"]] + 2.0 * (p[KP["left_wrist"]] - p[KP["left_elbow"]])
    obs = [cal.observe(skeleton(long_fore, (k + 1) / FPS, seq=k, n_views=_views(left_wrist=2))) for k in range(20)]
    assert obs[-1].calibrated
    assert "left_forearm" not in cal.result.segment_lengths_m                   # never measured with 3 views
    assert math.isclose(cal.result.segment_lengths_m["right_forearm"], 0.26, abs_tol=1e-9)
    bad_knee = p.copy()
    bad_knee[KP["left_knee"]] += [0.0, 0.0, -0.35]
    t = 2.0
    assert cal.observe(skeleton(bad_knee, t, n_views=_views(left_knee=2))).frame_accepted
    o = cal.observe(skeleton(bad_knee, t + 1 / FPS))
    assert not o.frame_accepted and "left_thigh_length_outlier" in o.reasons
    o = cal.observe(skeleton(p, t + 2 / FPS, n_views=_views(left_hip=2)))
    assert not o.frame_accepted and "trunk_few_views" in o.reasons             # trunk: whole-body hold


REFINE = {"enabled": True, "segments": ["left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm"],
          "max_samples": 30}


def test_segment_refinement_is_off_by_default_and_the_result_stays_frozen():
    cal = _cal()
    assert cal.refine_segments == ()
    p = human_pose()
    _feed(cal, p, n=20, n_views=_views(left_wrist=2))
    frozen = cal.result
    assert "left_forearm" not in frozen.segment_lengths_m
    obs = _feed(cal, p, t0=2.0, n=10)                                          # the wrist is observed now
    assert all(o.frame_accepted for o in obs) and cal.result is frozen


def test_segment_refinement_calibrates_an_arm_segment_missed_in_the_standing_window():
    """segment_refinement (2026-11-19): a forearm never seen with 3 views while standing gets its median from later
    accepted frames; a wrong standing median is replaced once observed lengths outnumber it; trunk / leg medians, the
    scale and the standing height never change; rejected frames and under-supported points add nothing."""
    cal = _cal(segment_refinement=copy.deepcopy(REFINE))
    p = human_pose()
    short = p.copy()                                                           # right wrist drawn towards the elbow
    short[KP["right_wrist"]] = p[KP["right_elbow"]] + 0.4 * (p[KP["right_wrist"]] - p[KP["right_elbow"]])
    _feed(cal, short, n=20, n_views=_views(left_wrist=2))
    r0 = cal.result
    assert "left_forearm" not in r0.segment_lengths_m
    assert math.isclose(r0.segment_lengths_m["right_forearm"], 0.4 * 0.26, abs_tol=1e-9)
    n_right = r0.segment_sample_counts["right_forearm"]
    o = cal.observe(skeleton(p, 2.0, n_views=_views(left_wrist=2)))            # 2-view wrist: still unobserved
    assert o.frame_accepted and "left_forearm" not in cal.result.segment_lengths_m
    bad = p.copy()
    bad[KP["left_knee"]] += [0.0, 0.0, -0.35]
    o = cal.observe(skeleton(bad, 2.0 + 1 / FPS))                              # rejected frame: no sample
    assert not o.frame_accepted and "left_forearm" not in cal.result.segment_lengths_m
    obs = _feed(cal, p, t0=2.1, n=3)
    assert all(x.frame_accepted for x in obs)
    r1 = cal.result
    assert r1.segment_sample_counts["left_forearm"] == 3
    assert math.isclose(r1.segment_lengths_m["left_forearm"], 0.26, abs_tol=1e-9)
    _feed(cal, p, t0=2.3, n=n_right + 2)                                       # correct lengths now outnumber the wrong ones
    r2 = cal.result
    assert math.isclose(r2.segment_lengths_m["right_forearm"], 0.26, abs_tol=1e-9)
    assert r2.segment_sample_counts["right_forearm"] <= REFINE["max_samples"]
    for key in ("left_thigh", "right_shank", "hip_width", "shoulder_width"):
        assert r2.segment_lengths_m[key] == r0.segment_lengths_m[key]
        assert r2.segment_sample_counts[key] == r0.segment_sample_counts[key]
    assert r2.scale == r0.scale and r2.standing_hip_height_m == r0.standing_hip_height_m
    assert r2.floor_offset_m == r0.floor_offset_m and r2.torso_length_m == r0.torso_length_m
    _feed(cal, p, t0=10.0, n=3 * REFINE["max_samples"])                         # the buffer is bounded
    assert cal.result.segment_sample_counts["left_forearm"] == REFINE["max_samples"]


def test_segment_refinement_restarts_with_the_calibration_and_checks_its_config():
    cal = _cal(segment_refinement=copy.deepcopy(REFINE))
    p = human_pose()
    _feed(cal, p, n=20, n_views=_views(left_wrist=2))
    _feed(cal, p, t0=1.0, n=5)
    assert "left_forearm" in cal.result.segment_lengths_m
    o = cal.observe(skeleton(p, 1.5 + cal.cfg["recalibrate_after_lost_s"] + 1.0, n_views=_views(left_wrist=2)))
    assert o.recalibrated == "lost_too_long" and cal.result is None and cal._refine_buf == {}
    with pytest.raises(ValueError):
        _cal(segment_refinement={"enabled": True, "segments": ["left_thigh"], "max_samples": 30})
    with pytest.raises(ValueError):
        _cal(segment_refinement={"enabled": True, "segments": [], "max_samples": 30})
    with pytest.raises(ValueError):
        _cal(segment_refinement={"enabled": True, "segments": ["left_forearm"], "max_samples": 2})


def test_operator_calibration_rejects_giant_shoulder_torso_and_out_of_workspace():
    cal = _cal(
        standing_shoulder_width_m_range=[0.22, 0.65],
        standing_torso_length_m_range=[0.30, 0.80],
        standing_hip_width_m_range=[0.10, 0.45],
        calibration_max_xy_radius_m=3.0,
    )
    giant = human_pose()
    giant[KP["right_shoulder"]] += [3.5, 0.0, 0.0]
    o_g = cal.observe(skeleton(giant, 0.1))
    assert not o_g.sample_accepted and "shoulder_width_implausible" in o_g.reasons

    outside = human_pose(root_xy_m=[-2.5, -3.5])
    o_out = cal.observe(skeleton(outside, 0.2))
    assert not o_out.sample_accepted and "calibration_outside_workspace" in o_out.reasons

    wide = human_pose()
    wide[KP["left_shoulder"], 1] += 0.25
    wide[KP["right_shoulder"], 1] -= 0.25
    obs = _feed(cal, wide, t0=1.0, n=20)
    assert cal.result is None and any(o.recalibrated == "calibration_implausible_shoulder_width" for o in obs)
