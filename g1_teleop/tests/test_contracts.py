"""Contract tests: quaternion order at every boundary, message validation, packing, keypoint layout, joint maps,
left/right mirror rule (重构方案 §6.3 self-check list)."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.contracts import conventions as cv
from g1_teleop.contracts import keypoints as kp
from g1_teleop.contracts.messages import (
    BODY_FRAMES_6D, BODY_POINTS_3D, REFERENCE_PACKED_SIZE, BodyFrames, BodyPose, FrameBundle, Keypoints2D,
    MotorCommand, RobotReference, RobotState, Skeleton3D, pack_reference, unpack_reference,
)
from g1_teleop.contracts.robot_spec import JointIndexMap, load_robot_spec

from .conftest import require_asset


# ---- quaternion conventions ------------------------------------------------------------------------------------------
def test_identity_is_wxyz_1000_and_scipy_round_trip():
    q = cv.quat_wxyz_from_rotation(Rotation.identity())
    assert np.allclose(q, [1.0, 0.0, 0.0, 0.0])
    rng = np.random.default_rng(1)
    for _ in range(50):
        r = Rotation.from_rotvec(rng.normal(size=3))
        q = cv.quat_wxyz_from_rotation(r)
        assert np.allclose(cv.quat_wxyz_to_xyzw(q), r.as_quat())
        assert np.allclose(cv.rotation_from_quat_wxyz(q).as_matrix(), r.as_matrix())
        assert np.allclose(cv.quat_xyzw_to_wxyz(cv.quat_wxyz_to_xyzw(q)), q)


def test_quat_helpers_reject_bad_input_and_keep_continuity():
    with pytest.raises(ValueError):
        cv.quat_normalize_wxyz([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        cv.quat_wxyz_to_xyzw([1.0, 0.0, 0.0])
    q = cv.quat_wxyz_from_rotation(Rotation.from_euler("z", 0.3))
    assert np.allclose(cv.quat_continuous_wxyz(q, -q), q)
    assert math.isclose(cv.quat_angle_rad(q, -q), 0.0, abs_tol=1e-7)


def test_yaw_tilt_roll_pitch_and_gravity():
    q = cv.quat_wxyz_from_rotation(Rotation.from_euler("ZYX", [0.7, 0.2, -0.1]))
    assert math.isclose(cv.yaw_from_quat_wxyz(q), 0.7, abs_tol=1e-9)
    roll, pitch = cv.roll_pitch_from_quat_wxyz(q)
    assert math.isclose(roll, -0.1, abs_tol=1e-9) and math.isclose(pitch, 0.2, abs_tol=1e-9)
    assert np.allclose(cv.projected_gravity_body(cv.IDENTITY_QUAT_WXYZ), [0.0, 0.0, -1.0])
    assert math.isclose(cv.tilt_rad_from_quat_wxyz(cv.IDENTITY_QUAT_WXYZ), 0.0, abs_tol=1e-12)
    h = cv.heading_quat_wxyz(q)
    assert math.isclose(cv.yaw_from_quat_wxyz(h), 0.7, abs_tol=1e-9)
    assert math.isclose(cv.tilt_rad_from_quat_wxyz(h), 0.0, abs_tol=1e-9)


def test_matrix_round_trip_and_rotation_check():
    r = Rotation.from_rotvec([0.1, -0.4, 0.9])
    assert np.allclose(cv.matrix_from_quat_wxyz(cv.quat_wxyz_from_matrix(r.as_matrix())), r.as_matrix())
    with pytest.raises(ValueError):
        cv.quat_wxyz_from_matrix(np.diag([1.0, 1.0, -1.0]))


# ---- keypoint layout -------------------------------------------------------------------------------------------------
def test_golden27_layout_matches_coco_wholebody():
    assert len(kp.GOLDEN_27_INDICES) == len(kp.GOLDEN_27_NAMES) == kp.NUM_KEYPOINTS == 27
    assert kp.GOLDEN_27_INDICES[23:] == (96, 108, 117, 129)
    assert kp.KP["left_index_mcp"] == 23 and kp.KP["right_pinky_mcp"] == 26
    assert kp.LEGS + kp.TRUNK  # non-empty groups
    perm = kp.MIRROR_PERMUTATION
    assert np.array_equal(perm[perm], np.arange(27))          # involution
    assert perm[kp.KP["nose"]] == kp.KP["nose"]
    assert perm[kp.KP["left_heel"]] == kp.KP["right_heel"]


def test_mirror_points_swaps_labels_and_flips_y():
    rng = np.random.default_rng(2)
    p = rng.normal(size=(27, 3))
    m = kp.mirror_points_y(p)
    assert np.allclose(m[kp.KP["right_wrist"]], p[kp.KP["left_wrist"]] * [1.0, -1.0, 1.0])
    assert np.allclose(kp.mirror_points_y(m), p)


# ---- messages --------------------------------------------------------------------------------------------------------
def _skeleton(valid_all=True) -> Skeleton3D:
    pts = np.random.default_rng(3).normal(size=(27, 3))
    valid = np.ones(27, bool)
    n_views = np.full(27, 3)
    reproj = np.full(27, 1.5)
    if not valid_all:
        valid[23:] = False
        pts[23:] = np.nan
        n_views[23:] = 0
        reproj[23:] = np.nan
    return Skeleton3D(seq=1, t_capture_s=0.5, points_m=pts, valid=valid, n_views=n_views, reproj_px=reproj,
                      tracking_state="OK", filtered="none", backend="synthetic")


def test_skeleton_validation():
    _skeleton().validate()
    _skeleton(valid_all=False).validate()
    bad = _skeleton()
    bad.valid[0] = False          # invalid but finite -> must be NaN
    with pytest.raises(ValueError):
        bad.validate()
    bad2 = _skeleton()
    bad2.tracking_state = "FINE"
    with pytest.raises(ValueError):
        bad2.validate()


def test_frame_bundle_and_keypoints2d_validation():
    b = FrameBundle(seq=0, t_capture_s=1.0, t_host_rx_s=2.0, images=np.zeros((4, 8, 10), np.uint8),
                    pixel_format="BayerRG8", valid_cam_mask=np.array([1, 1, 0, 1], bool),
                    dev_timestamps_s=np.array([1.0, 1.0, np.nan, 1.0]), camera_serials=("a", "b", "c", "d"),
                    exposure_us=2000.0)
    b.validate()
    assert b.bundle_valid
    b.valid_cam_mask[2] = True     # valid camera without timestamp
    with pytest.raises(ValueError):
        b.validate()
    k = Keypoints2D(seq=0, t_capture_s=1.0, uvc=np.zeros((4, 27, 3)), camera_serials=("a", "b", "c", "d"),
                    backend="test")
    k.validate()
    k.uvc[0, 0, 2] = 1.5
    with pytest.raises(ValueError):
        k.validate()


def test_body_frames_validation_and_position_only_points():
    good = {n: BodyPose(np.zeros(3), np.array([1.0, 0, 0, 0]), 1.0, 1.0) for n in BODY_FRAMES_6D}
    good.update({n: BodyPose(np.zeros(3), None, 1.0, 0.0) for n in BODY_POINTS_3D})
    BodyFrames(seq=0, t_capture_s=0.0, poses=good).validate()
    bad = dict(good)
    bad["left_knee"] = BodyPose(np.zeros(3), np.array([1.0, 0, 0, 0]), 1.0, 1.0)
    with pytest.raises(ValueError):
        BodyFrames(seq=0, t_capture_s=0.0, poses=bad).validate()
    with pytest.raises(ValueError):   # a free axis must state its assumption
        BodyPose(np.zeros(3), np.array([1.0, 0, 0, 0]), 1.0, 0.5, free_axis="y").validate()
    with pytest.raises(ValueError):   # unknown position must be NaN with quality 0
        BodyPose(np.full(3, np.nan), None, 0.5, 0.0).validate()


def _reference() -> RobotReference:
    rng = np.random.default_rng(4)
    q = cv.quat_wxyz_from_rotation(Rotation.from_rotvec([0.0, 0.1, 0.4]))
    return RobotReference(seq=7, t_capture_s=12.5, t_host_publish_s=100.25, root_pos_m=np.array([0.1, -0.2, 0.79]),
                          root_quat_wxyz=q, joint_pos_rad=rng.normal(size=29) * 0.1,
                          root_lin_vel_m_s=rng.normal(size=3), root_ang_vel_rad_s=rng.normal(size=3),
                          joint_vel_rad_s=rng.normal(size=29), status="tracking", source="keypoint_ik")


def test_reference_pack_round_trip_and_legacy_layout():
    ref = _reference()
    ref.validate()
    buf = pack_reference(ref)
    assert buf.shape == (REFERENCE_PACKED_SIZE,) == (77,)
    back = unpack_reference(buf)
    for name in ("root_pos_m", "root_quat_wxyz", "joint_pos_rad", "root_lin_vel_m_s", "root_ang_vel_rad_s",
                 "joint_vel_rad_s"):
        assert np.array_equal(getattr(back, name), getattr(ref, name))
    assert (back.seq, back.status, back.source) == (7, "tracking", "keypoint_ik")
    assert back.t_capture_s == 12.5 and back.t_host_publish_s == 100.25
    q36, dq35 = ref.to_q36(), ref.to_dq35()
    assert q36.shape == (36,) and dq35.shape == (35,)
    assert np.array_equal(q36[3:7], ref.root_quat_wxyz)
    legacy = RobotReference.from_q36_dq35(q36, dq35, seq=7, t_capture_s=12.5, status="tracking", source="replay")
    assert np.array_equal(legacy.to_q36(), q36) and np.array_equal(legacy.to_dq35(), dq35)
    buf[0] = 99.0
    with pytest.raises(ValueError):
        unpack_reference(buf)


def test_reference_validation_rejects_non_unit_quaternion_and_unknown_status():
    ref = _reference()
    ref.root_quat_wxyz = np.array([2.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        ref.validate()
    ref = _reference()
    ref.status = "following"
    with pytest.raises(ValueError):
        ref.validate()


def test_robot_state_and_motor_command_shapes():
    RobotState(t_rx_s=0.0, q=np.zeros(29), dq=np.zeros(29), quat_wxyz=np.array([1.0, 0, 0, 0]),
               gyro_body=np.zeros(3)).validate()
    MotorCommand(q=np.zeros(29), dq=np.zeros(29), kp=np.ones(29), kd=np.ones(29), tau=np.zeros(29),
                 phase="STANCE").validate()
    with pytest.raises(ValueError):
        MotorCommand(q=np.zeros(29), dq=np.zeros(29), kp=-np.ones(29), kd=np.ones(29), tau=np.zeros(29),
                     phase="STANCE").validate()


# ---- robot spec and joint maps ----------------------------------------------------------------------------------------
def test_robot_spec_loads_and_is_consistent():
    spec = load_robot_spec()
    assert spec.n == 29
    assert spec.joint_names[0] == "left_hip_pitch_joint" and spec.joint_names[-1] == "right_wrist_yaw_joint"
    assert np.all(spec.lower < spec.upper)
    assert np.all((spec.default_stance >= spec.lower) & (spec.default_stance <= spec.upper))
    assert len(spec.subsets["body_23dof_no_wrist"]) == 23
    grouped = sum((list(v) for v in spec.groups.values()), [])
    assert sorted(grouped) == sorted(spec.joint_names)     # groups partition the body


def test_joint_index_map_round_trip_and_subset():
    spec = load_robot_spec()
    rng = np.random.default_rng(5)
    perm_names = list(spec.joint_names)
    rng.shuffle(perm_names)
    m = JointIndexMap(spec.joint_names, perm_names)
    x = rng.normal(size=29)
    assert np.array_equal(m.to_src(m.to_dst(x)), x)
    sub = JointIndexMap(spec.joint_names, spec.subsets["body_23dof_no_wrist"], allow_subset=True)
    y = sub.to_src(sub.to_dst(x), fill=np.nan)
    wrist = spec.indices(spec.groups["left_wrist"] + spec.groups["right_wrist"])
    assert np.all(np.isnan(y[wrist]))
    keep = np.setdiff1d(np.arange(29), wrist)
    assert np.array_equal(y[keep], x[keep])
    with pytest.raises(ValueError):
        JointIndexMap(spec.joint_names, spec.subsets["body_23dof_no_wrist"])     # subset not declared
    with pytest.raises(ValueError):
        JointIndexMap(spec.joint_names, ["left_hip_pitch_joint", "not_a_joint"], allow_subset=True)


def test_mirror_rule_is_an_involution_and_respects_limits():
    spec = load_robot_spec()
    rng = np.random.default_rng(6)
    q = rng.uniform(spec.lower, spec.upper)
    assert np.allclose(spec.mirror(spec.mirror(q)), q)
    # mirrored limits: the mirror of the lower bound vector must be a valid pose range of the other side
    lo_m = np.minimum(spec.mirror(spec.lower), spec.mirror(spec.upper))
    hi_m = np.maximum(spec.mirror(spec.lower), spec.mirror(spec.upper))
    assert np.allclose(lo_m, spec.lower) and np.allclose(hi_m, spec.upper)


def test_mirror_rule_matches_mjcf_axes():
    """Left/right joints share the same axis in the SONIC G1 model, so the swap + roll/yaw sign rule is a mirror."""
    path = require_asset("g1_mjcf_sonic_body")
    spec = load_robot_spec()
    axes = {}
    for j in ET.parse(path).getroot().iter("joint"):
        name = j.get("name")
        if name in spec.joint_names:
            axes[name] = np.array([float(v) for v in (j.get("axis") or "0 0 1").split()])
    assert set(axes) == set(spec.joint_names)
    perm, sign = spec.mirror_permutation_and_sign()
    for i, name in enumerate(spec.joint_names):
        other = spec.joint_names[perm[i]]
        assert np.allclose(axes[name], axes[other]), (name, other)
        a = axes[name] / np.linalg.norm(axes[name])
        # mirror through XZ: an axis along Y keeps its rotation sign, along X or Z flips it
        expected = 1.0 if abs(a[1]) > 0.99 else -1.0
        assert sign[i] == expected, name
