"""Integration and unit tests for Leju Roban S17 (21 DoF) embedded in g1_teleop:
spec + MJCF axes/mirror, kinematic model + retargeting, HEFT CSV, HeftPolicy, RobanPhysicsPlant,
and full G1Controller (WholeBodyController) closed-loop state machine.
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.conventions import quat_wxyz_from_rotation, tilt_rad_from_quat_wxyz
from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS, mirror_points_y
from g1_teleop.contracts.messages import MotorCommand, RobotReference, RobotState, Skeleton3D
from g1_teleop.contracts.robot_spec import JointIndexMap, load_robot_spec
from g1_teleop.retargeting.heft_csv import export_heft_deploy_csv, load_heft_deploy_csv, load_heft_deploy_references
from g1_teleop.wbc_deploy.controller import G1Controller, WholeBodyController
from g1_teleop.wbc_deploy.interfaces import WholeBodyPolicy
from g1_teleop.wbc_deploy.policies import POLICY_NAMES, HeftPolicy, load_policy
from g1_teleop.wbc_deploy.policies.heft import default_reference as heft_default_reference
from g1_teleop.wbc_deploy.roban_sim import RobanPhysicsPlant

from .conftest import require_asset


# ---- RobotSpec & MJCF mirror consistency ----------------------------------------------------------------------------
def test_roban_spec_loads_and_mirror_matches_mjcf_axes():
    spec = load_robot_spec("robot_roban_s17_21dof")
    assert spec.n == 21
    assert spec.joint_names[0] == "leg_l1_joint"
    assert spec.joint_names[-1] == "zarm_r4_joint"
    assert np.all(spec.lower < spec.upper)
    assert np.all((spec.default_stance >= spec.lower) & (spec.default_stance <= spec.upper))
    grouped = sum((list(v) for v in spec.groups.values()), [])
    assert sorted(grouped) == sorted(spec.joint_names)
    heft_order = spec.subsets["heft_policy_21dof"]
    assert len(heft_order) == 21 and heft_order[0] == "waist_yaw_joint"
    jmap = JointIndexMap(spec.joint_names, heft_order)
    x = np.arange(21, dtype=np.float64)
    assert np.array_equal(jmap.to_src(jmap.to_dst(x)), x)

    # Mirror involution & limits (upstream biped_s17.xml has 1e-4 rad asymmetry on zarm_l2/r2)
    rng = np.random.default_rng(17)
    q = rng.uniform(spec.lower, spec.upper)
    assert np.allclose(spec.mirror(spec.mirror(q)), q)
    lo_m = np.minimum(spec.mirror(spec.lower), spec.mirror(spec.upper))
    hi_m = np.maximum(spec.mirror(spec.lower), spec.mirror(spec.upper))
    assert np.allclose(lo_m, spec.lower, atol=2e-4) and np.allclose(hi_m, spec.upper, atol=2e-4)

    # Verify XZ-plane axial-vector reflection against actual biped_s17.xml joint axes
    body_xml = require_asset("roban_s17_mjcf_body")
    axes = {}
    for j in ET.parse(body_xml).getroot().iter("joint"):
        name = j.get("name")
        if name in spec.joint_names:
            a = np.array([float(v) for v in (j.get("axis") or "0 0 1").split()], dtype=np.float64)
            axes[name] = a / np.linalg.norm(a)
    assert set(axes) == set(spec.joint_names)
    perm, sign = spec.mirror_permutation_and_sign()
    for i, name in enumerate(spec.joint_names):
        other = spec.joint_names[perm[i]]
        # Reflection of an axial vector across the XZ plane (y -> -y): (ax, ay, az) -> (-ax, +ay, -az)
        reflected = axes[name] * np.array([-1.0, 1.0, -1.0])
        assert np.allclose(sign[i] * axes[other], reflected, atol=1e-4), (name, other, axes[name], axes[other], sign[i])


# ---- Multi-DoF messages ---------------------------------------------------------------------------------------------
def test_multi_dof_messages_validate_for_roban_21dof():
    ref = heft_default_reference(root_xy=(0.1, -0.2), yaw_rad=0.25, seq=3, t_capture_s=1.0, status="tracking", source="keypoint_ik")
    assert ref.n_joints == 21
    ref.validate()
    ref.validate(n_joints=21)
    with pytest.raises(ValueError):
        ref.validate(n_joints=29)
    q28, dq27 = ref.to_q(), ref.to_dq()
    assert q28.shape == (28,) and dq27.shape == (27,)
    with pytest.raises(ValueError):
        ref.to_q36()
    back = RobotReference.from_q_dq(q28, dq27, seq=3, t_capture_s=1.0, status="tracking", source="keypoint_ik")
    assert np.allclose(back.to_q(), q28) and np.allclose(back.to_dq(), dq27)

    st = RobotState(t_rx_s=0.0, q=np.zeros(21), dq=np.zeros(21), quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro_body=np.zeros(3))
    st.validate(n_joints=21)
    cmd = MotorCommand(q=np.zeros(21), dq=np.zeros(21), kp=np.ones(21), kd=np.ones(21), tau=np.zeros(21), phase="STANCE")
    cmd.validate(n_joints=21)


# ---- Kinematic model & KeypointIKRetargeter -------------------------------------------------------------------------
def _synthetic_standing_skeleton(seq: int, t_s: float, *, left_arm_raise: bool = False, mirror: bool = False) -> Skeleton3D:
    pts = np.full((NUM_KEYPOINTS, 3), np.nan, dtype=np.float64)
    # Upright person facing +X, ~1.72 m tall, floor z = 0
    pts[KP["nose"]] = [0.08, 0.0, 1.62]
    pts[KP["left_eye"]] = [0.07, 0.03, 1.65]
    pts[KP["right_eye"]] = [0.07, -0.03, 1.65]
    pts[KP["left_ear"]] = [0.0, 0.08, 1.64]
    pts[KP["right_ear"]] = [0.0, -0.08, 1.64]
    pts[KP["left_shoulder"]] = [0.0, 0.19, 1.42]
    pts[KP["right_shoulder"]] = [0.0, -0.19, 1.42]
    pts[KP["left_elbow"]] = [0.0, 0.22, 1.12]
    pts[KP["right_elbow"]] = [0.0, -0.22, 1.12]
    pts[KP["left_wrist"]] = [0.05, 0.22, 0.85]
    pts[KP["right_wrist"]] = [0.05, -0.22, 0.85]
    if left_arm_raise:
        pts[KP["left_elbow"]] = [0.24, 0.20, 1.42]
        pts[KP["left_wrist"]] = [0.48, 0.20, 1.50]
    pts[KP["left_hip"]] = [0.0, 0.11, 0.92]
    pts[KP["right_hip"]] = [0.0, -0.11, 0.92]
    pts[KP["left_knee"]] = [0.02, 0.11, 0.49]
    pts[KP["right_knee"]] = [0.02, -0.11, 0.49]
    pts[KP["left_ankle"]] = [0.0, 0.11, 0.08]
    pts[KP["right_ankle"]] = [0.0, -0.11, 0.08]
    pts[KP["left_heel"]] = [-0.04, 0.11, 0.01]
    pts[KP["right_heel"]] = [-0.04, -0.11, 0.01]
    pts[KP["left_big_toe"]] = [0.16, 0.09, 0.01]
    pts[KP["right_big_toe"]] = [0.16, -0.09, 0.01]
    pts[KP["left_small_toe"]] = [0.14, 0.14, 0.01]
    pts[KP["right_small_toe"]] = [0.14, -0.14, 0.01]
    pts[KP["left_index_mcp"]] = pts[KP["left_wrist"]] + [0.06, -0.02, -0.02]
    pts[KP["left_pinky_mcp"]] = pts[KP["left_wrist"]] + [0.06, 0.02, -0.02]
    pts[KP["right_index_mcp"]] = pts[KP["right_wrist"]] + [0.06, 0.02, -0.02]
    pts[KP["right_pinky_mcp"]] = pts[KP["right_wrist"]] + [0.06, -0.02, -0.02]
    if mirror:
        pts = mirror_points_y(pts)
    valid = np.all(np.isfinite(pts), axis=1)
    return Skeleton3D(
        seq=seq,
        t_capture_s=t_s,
        points_m=pts,
        valid=valid,
        n_views=np.where(valid, 4, 0),
        reproj_px=np.where(valid, 1.0, np.nan),
        tracking_state="OK",
        filtered="none",
        backend="synthetic",
    )


def test_roban_kinematic_model_and_geometry():
    require_asset("roban_s17_mjcf_scene_rl")
    require_asset("roban_s17_mjcf_body")
    from g1_teleop.retargeting.robot_model import load_kinematic_model, retarget_geometry

    cfg = load_config("retarget_keypoint_ik_roban_s17")
    spec = load_robot_spec("robot_roban_s17_21dof")
    model = load_kinematic_model(cfg["robot"], spec)
    assert model.nq == 28 and model.nv == 27
    assert [model.joint(i).name for i in range(1, model.njnt)] == list(spec.joint_names)
    geom = retarget_geometry(model, cfg["robot"]["bodies"])
    assert 0.70 < geom.pelvis_rest_z < 0.80
    assert 0.45 < geom.robot_leg_length_m < 0.55
    assert np.isclose(geom.lengths["left"]["thigh"], geom.lengths["right"]["thigh"], atol=1e-4)
    assert np.isclose(geom.lengths["left"]["shank"], geom.lengths["right"]["shank"], atol=1e-4)
    assert np.isclose(geom.lengths["left"]["upper"], geom.lengths["right"]["upper"], atol=1e-4)
    assert np.isclose(geom.lengths["left"]["fore"], geom.lengths["right"]["fore"], atol=1e-4)


def test_roban_keypoint_ik_standing_mirror_limits_and_arm_freeze():
    pytest.importorskip("mink")
    require_asset("roban_s17_mjcf_scene_rl")
    require_asset("roban_s17_mjcf_body")
    from g1_teleop.retargeting.keypoint_ik import KeypointIKRetargeter
    import math

    rt_a = KeypointIKRetargeter("retarget_keypoint_ik_roban_s17")
    rt_b = KeypointIKRetargeter("retarget_keypoint_ik_roban_s17")
    spec = rt_a.spec

    # Calibrate for 0.6 s, then raise left arm (vs mirrored right arm) for 1.0 s
    ref_a = ref_b = None
    for k in range(55):
        t_s = k * (1.0 / 30.0)
        raise_arm = k >= 25
        ref_a = rt_a.step(_synthetic_standing_skeleton(k, t_s, left_arm_raise=raise_arm, mirror=False))
        ref_b = rt_b.step(_synthetic_standing_skeleton(k, t_s, left_arm_raise=raise_arm, mirror=True))
        ref_a.validate(n_joints=21)
        ref_b.validate(n_joints=21)
        assert np.all(ref_a.joint_pos_rad >= spec.lower - 1e-6) and np.all(ref_a.joint_pos_rad <= spec.upper + 1e-6)

    assert ref_a.status == "tracking" and ref_b.status == "tracking"
    # Left arm moved substantially relative to neutral right arm
    l_arm = spec.group_indices("left_arm")
    r_arm = spec.group_indices("right_arm")
    assert float(np.linalg.norm(ref_a.joint_pos_rad[l_arm] - rt_a.posture_q[l_arm])) > 0.5
    # Mirror equivariance (exact up to QP tolerance)
    assert np.allclose(ref_b.joint_pos_rad, spec.mirror(ref_a.joint_pos_rad), atol=0.05)

    # LOST frame must hold pose with zero velocity and status no_valid_reference
    lost = _synthetic_standing_skeleton(55, 55 / 30.0)
    lost.tracking_state = "LOST"
    r_lost = rt_a.step(lost)
    assert r_lost.status == "no_valid_reference"
    assert np.allclose(r_lost.joint_pos_rad, ref_a.joint_pos_rad)
    assert np.allclose(r_lost.joint_vel_rad_s, 0.0)

    # Corrupted right forearm length triggers arm_freeze on right arm only
    corrupt = _synthetic_standing_skeleton(56, 56 / 30.0, left_arm_raise=True)
    corrupt.points_m[KP["right_wrist"]] += np.array([0.8, 0.0, 0.0])
    r_arm_freeze = rt_a.step(corrupt)
    assert r_arm_freeze.status == "tracking"
    assert "right" in rt_a.last_diagnostics.arm_rejected
    assert "left" not in rt_a.last_diagnostics.arm_rejected
    assert np.allclose(r_arm_freeze.joint_pos_rad[r_arm], ref_a.joint_pos_rad[r_arm], atol=1e-4)


def test_roban_keypoint_ik_foot_hold_arm_refinement_bridge_and_shoulder_limits():
    """Regression suite for Dec 4 real-robot post-mortem fixes:
    1. Pelvis-relative foot hold prevents hip_yaw (+-100 deg) windup & 70 deg snap when turning with feet occluded.
    2. segment_refinement + arm_two_view_bridge prevents permanent right-arm freeze when calibration lacks 3-view wrists.
    3. Re-freezing mid arm_release_blend produces zero jump; narrowed shoulder overrides stay inside spec limits.
    """
    pytest.importorskip("mink")
    require_asset("roban_s17_mjcf_scene_rl")
    require_asset("roban_s17_mjcf_body")
    from g1_teleop.retargeting.keypoint_ik import KeypointIKRetargeter
    import math

    rt = KeypointIKRetargeter("retarget_keypoint_ik_roban_s17")
    spec = rt.spec
    j_l3 = spec.index("leg_l3_joint")
    j_r3 = spec.index("leg_r3_joint")
    j_r1 = spec.index("zarm_r1_joint")
    j_r2 = spec.index("zarm_r2_joint")
    r_arm = spec.group_indices("right_arm")
    dt = 0.02

    # 1. Calibrate for 0.6 s while right wrist only has 2 views (reproducing Dec 4 Epoch 11!)
    for k in range(30):
        sk = _synthetic_standing_skeleton(k, k * dt)
        sk.n_views[KP["right_wrist"]] = 2
        ref = rt.step(sk)
    assert ref.status == "tracking"
    # Right arm initially uncalibrated, then unlocks after >= 3 genuine 3-view frames via segment_refinement
    # Run past startup_blend_s (t > 1.1 s, k=55) so freeze/re-freeze test isolates arm_release_blend cleanly.
    for k in range(30, 56):
        sk = _synthetic_standing_skeleton(k, k * dt, left_arm_raise=True, mirror=True)
        ref = rt.step(sk)
    assert "right" not in rt.last_diagnostics.arm_rejected

    # Clean 2-view right wrist post-calibration is bridged (no freeze), while corrupted 2-view bone outlier is frozen
    sk_2v = _synthetic_standing_skeleton(56, 56 * dt, left_arm_raise=True, mirror=True)
    sk_2v.n_views[KP["right_wrist"]] = 2
    sk_2v.reproj_px[KP["right_wrist"]] = 1.5
    ref_2v = rt.step(sk_2v)
    assert ref_2v.status == "tracking" and "right" not in rt.last_diagnostics.arm_rejected

    sk_bad2v = _synthetic_standing_skeleton(57, 57 * dt, left_arm_raise=True, mirror=True)
    sk_bad2v.n_views[KP["right_wrist"]] = 2
    sk_bad2v.points_m[KP["right_wrist"]] += np.array([1.2, 0.0, 0.0])  # multi-person 1.2 m error
    ref_bad2v = rt.step(sk_bad2v)
    assert ref_bad2v.status == "tracking" and "right" in rt.last_diagnostics.arm_rejected

    # Start unfreezing (arm_release_blend), then immediately re-freeze mid-blend -> zero step jump!
    sk_ok = _synthetic_standing_skeleton(58, 58 * dt)
    ref_unfrz = rt.step(sk_ok)
    sk_refrz = _synthetic_standing_skeleton(59, 59 * dt)
    sk_refrz.points_m[KP["right_wrist"]] += np.array([1.2, 0.0, 0.0])
    ref_refrz = rt.step(sk_refrz)
    assert "right" in rt.last_diagnostics.arm_rejected
    assert float(np.max(np.abs(ref_refrz.joint_pos_rad[r_arm] - ref_unfrz.joint_pos_rad[r_arm]))) < 1e-4

    # 2. Rotate operator 90 deg while foot toes are unobserved (< 3 views), then restore feet -> no +-100 deg windup or snap
    prev_q = ref_refrz.joint_pos_rad.copy()
    max_hip_yaw_deg = 0.0
    max_step_deg = 0.0
    for step_i in range(60, 120):
        yaw = math.radians(90.0) * min(1.0, (step_i - 60) / 35.0)
        c, s = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        sk = _synthetic_standing_skeleton(step_i, step_i * dt)
        sk.points_m = sk.points_m @ Rz.T
        if step_i < 100:  # hide foot toes for 0.8 s while turning 90 deg
            for name in ("left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel"):
                sk.n_views[KP[name]] = 2
        ref = rt.step(sk)
        q = ref.joint_pos_rad
        max_hip_yaw_deg = max(max_hip_yaw_deg, float(np.degrees(abs(q[j_l3]))), float(np.degrees(abs(q[j_r3]))))
        max_step_deg = max(max_step_deg, float(np.degrees(np.max(np.abs(q - prev_q)))))
        # Narrowed shoulder overrides strictly enforced
        assert -2.80 - 1e-4 <= q[j_r1] <= 1.40 + 1e-4
        assert -1.92 - 1e-4 <= q[j_r2] <= 0.45 + 1e-4
        prev_q = q.copy()
    assert max_hip_yaw_deg < 30.0, f"hip yaw wound up to {max_hip_yaw_deg:.1f} deg"
    assert max_step_deg < 12.0, f"single-frame joint jump reached {max_step_deg:.1f} deg"


def test_roban_keypoint_ik_trunk_two_view_bridge_and_fail_closed():
    """Fix 2 regression (Dec 7 fall): post-calibration 2-view trunk bridge prevents whole-body blackout when
    1-2 trunk corners drop to 2 clean views during turns, while strictly failing closed pre-calibration,
    on high reprojection error, corrupted calibrated geometry, < min_3v_anchors, or > max_bridge_s."""
    pytest.importorskip("mink")
    require_asset("roban_s17_mjcf_scene_rl")
    require_asset("roban_s17_mjcf_body")
    from g1_teleop.retargeting.keypoint_ik import KeypointIKRetargeter
    import math

    # G1 default config keeps trunk_two_view_bridge disabled (isolation)
    g1_cfg = load_config("retarget_keypoint_ik")
    assert not (g1_cfg.get("trunk_two_view_bridge") or {}).get("enabled", False)

    rt = KeypointIKRetargeter("retarget_keypoint_ik_roban_s17")
    assert rt.trunk_bridge_enabled is True
    dt = 0.02

    # 1. Pre-calibration: 2-view left_hip MUST NOT be bridged or accepted into calibration medians
    for k in range(30):
        sk = _synthetic_standing_skeleton(k, k * dt)
        sk.n_views[KP["left_hip"]] = 2
        sk.reproj_px[KP["left_hip"]] = 1.5
        ref = rt.step(sk)
        assert ref.status == "calibrating" and rt.last_diagnostics.trunk_bridged == ()

    # 2. Calibrate cleanly with 4-view standing samples
    k = 30
    for _ in range(32):
        ref = rt.step(_synthetic_standing_skeleton(k, k * dt))
        k += 1
    assert ref.status == "tracking"

    # 3. Turn 40 deg CW over 20 frames with left_hip at 2 clean views (and 5 frames with BOTH hips at 2 views,
    #    shoulders at 4 views = 2 3-view anchors) -> continuous tracking with zero blackout or jump!
    def _rot_sk(seq_i: int, yaw_deg: float) -> Skeleton3D:
        yr = math.radians(yaw_deg)
        c, s = math.cos(yr), math.sin(yr)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        sk = _synthetic_standing_skeleton(seq_i, seq_i * dt)
        sk.points_m = sk.points_m @ Rz.T
        return sk

    def _q_ang_deg(qa, qb) -> float:
        return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(qa, qb))))))

    prev_ref = ref
    max_rot_step = 0.0
    for i in range(20):
        sk = _rot_sk(k, -2.0 * (i + 1))
        sk.n_views[KP["left_hip"]] = 2
        sk.reproj_px[KP["left_hip"]] = 2.5
        if i >= 15:
            sk.n_views[KP["right_hip"]] = 2
            sk.reproj_px[KP["right_hip"]] = 2.8
        r = rt.step(sk)
        r.validate(n_joints=21)
        assert r.status == "tracking", rt.last_diagnostics.reasons
        expected_bridged = ("left_hip", "right_hip") if i >= 15 else ("left_hip",)
        assert rt.last_diagnostics.trunk_bridged == expected_bridged
        max_rot_step = max(max_rot_step, _q_ang_deg(prev_ref.root_quat_wxyz, r.root_quat_wxyz))
        prev_ref = r
        k += 1
    assert max_rot_step < 8.0

    # Refresh 3-view anchor cleanly
    r_3v = rt.step(_rot_sk(k, -40.0))
    assert r_3v.status == "tracking" and rt.last_diagnostics.trunk_bridged == ()
    k += 1

    # 4. Fail-closed checks:
    # (a) Reprojection > 5.0 px -> rejected
    sk_rp = _rot_sk(k, -40.0)
    sk_rp.n_views[KP["left_hip"]] = 2
    sk_rp.reproj_px[KP["left_hip"]] = 6.5
    r_rp = rt.step(sk_rp)
    assert r_rp.status == "no_valid_reference" and rt.last_diagnostics.trunk_bridged == ()
    k += 1

    # (b) Corrupted 2-view triangulation violating calibrated hip_width -> rejected
    sk_geom = _rot_sk(k, -40.0)
    sk_geom.n_views[KP["left_hip"]] = 2
    sk_geom.reproj_px[KP["left_hip"]] = 2.0
    sk_geom.points_m[KP["left_hip"]] += np.array([0.0, 0.25, 0.0])  # hip width > 1.35x calibrated
    r_geom = rt.step(sk_geom)
    assert r_geom.status == "no_valid_reference" and rt.last_diagnostics.trunk_bridged == ()
    k += 1

    # (c) Fewer than min_3v_anchors (3 trunk corners at 2 views, only 1 at 4 views) -> rejected
    sk_1anc = _rot_sk(k, -40.0)
    for name in ("left_hip", "right_hip", "left_shoulder"):
        sk_1anc.n_views[KP[name]] = 2
        sk_1anc.reproj_px[KP[name]] = 2.0
    r_1anc = rt.step(sk_1anc)
    assert r_1anc.status == "no_valid_reference" and rt.last_diagnostics.trunk_bridged == ()
    k += 1

    # (d) Duration > max_bridge_s (1.5 s = 75 frames) -> bridges while <= 1.5 s, then fails closed!
    rt.step(_rot_sk(k, -40.0))  # fresh 3-view timestamp
    k += 1
    statuses_dur = []
    for _ in range(85):
        sk_d = _rot_sk(k, -40.0)
        sk_d.n_views[KP["left_hip"]] = 2
        sk_d.reproj_px[KP["left_hip"]] = 2.0
        statuses_dur.append(rt.step(sk_d).status)
        k += 1
    assert statuses_dur[0] == "tracking" and statuses_dur[70] == "tracking"
    assert statuses_dur[-1] == "no_valid_reference" and rt.last_diagnostics.trunk_bridged == ()


def test_roban_keypoint_ik_live_log_replay():
    pytest.importorskip("mink")
    require_asset("roban_s17_mjcf_scene_rl")
    require_asset("roban_s17_mjcf_body")
    require_asset("live_frames_dqzero")
    from g1_teleop.eval.datasets import iter_live_frame_log
    from g1_teleop.retargeting.keypoint_ik import KeypointIKRetargeter
    import math

    rt = KeypointIKRetargeter("retarget_keypoint_ik_roban_s17")
    skeletons = [f.skeleton for f in iter_live_frame_log("live_frames_dqzero", start=7900, stop=8500)]
    statuses = []
    for sk in skeletons:
        ref = rt.step(sk)
        ref.validate(n_joints=21)
        assert np.all(ref.joint_pos_rad >= rt.spec.lower - 1e-6) and np.all(ref.joint_pos_rad <= rt.spec.upper + 1e-6)
        statuses.append(ref.status)
    assert statuses[0] == "calibrating" and statuses.count("tracking") > 100


# ---- HEFT deploy CSV round-trip -------------------------------------------------------------------------------------
def test_heft_deploy_csv_round_trip_and_official_load(tmp_path):
    rng = np.random.default_rng(11)
    q = np.zeros((5, 28), dtype=np.float64)
    q[:, 2] = 0.75
    q[:, 3] = 1.0
    q[:, 7:] = rng.normal(scale=0.1, size=(5, 21))
    dq = np.zeros((5, 27), dtype=np.float64)
    dq[:, 6:] = rng.normal(scale=0.2, size=(5, 21))

    out = export_heft_deploy_csv(tmp_path / "traj.csv", q, dq)
    raw = np.loadtxt(out, delimiter="\t", skiprows=1)
    assert raw.shape == (5, 49)
    # Column 7 is waist_yaw_joint with sign -1 (SDK index 12 -> q col 19)
    assert np.allclose(raw[:, 7], -q[:, 7 + 12])
    q_back, dq_back = load_heft_deploy_csv(out)
    assert np.allclose(q_back, q)
    assert np.allclose(dq_back[:, 6:], dq[:, 6:])

    walk_csv = require_asset("heft_roban_s17_walk_csv")
    refs = load_heft_deploy_references(walk_csv)
    assert len(refs) > 100
    refs[0].validate(n_joints=21)


# ---- HeftPolicy & RobanPhysicsPlant & Full Controller Closed Loop ---------------------------------------------------
def test_heft_policy_contract_and_fail_closed():
    require_asset("heft_roban_s17_10w_onnx")
    assert "heft_roban_s17" in POLICY_NAMES
    pol, cfg, dref = load_policy("heft_roban_s17", sim=True)
    assert isinstance(pol, WholeBodyPolicy)
    assert isinstance(pol, HeftPolicy)
    assert pol.n_joints == 21
    assert pol.kp.shape == (21,) and pol.kd.shape == (21,) and pol.default_q.shape == (21,)

    st = RobotState(t_rx_s=0.0, q=np.zeros(21), dq=np.zeros(21), quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro_body=np.zeros(3))
    ref = dref()

    # Bad reference must raise WITHOUT mutating boot counter or history
    bad_ref = copy.deepcopy(ref)
    bad_ref.joint_pos_rad[3] = np.nan
    boot_before = pol._boot_counter
    with pytest.raises(ValueError):
        pol.step(st, bad_ref)
    assert pol._boot_counter == boot_before and not pol._history_primed

    # Wrong joint count raises
    bad_state = RobotState(t_rx_s=0.0, q=np.zeros(20), dq=np.zeros(20), quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro_body=np.zeros(3))
    with pytest.raises(ValueError):
        pol.step(bad_state, ref)

    # Valid step succeeds and advances state
    q_des = pol.step(st, ref)
    assert q_des.shape == (21,) and np.all(np.isfinite(q_des))
    assert pol._history_primed and pol._boot_counter == boot_before - 1.0


def test_heft_standing_and_official_walk_clip_closed_loop():
    require_asset("heft_roban_s17_10w_onnx")
    require_asset("roban_s17_mjcf_scene_rl")
    require_asset("roban_s17_mjcf_body")
    require_asset("heft_roban_s17_walk_csv")

    from g1_teleop.tools.roban_closed_loop import run_stand_case, run_walk_csv_case

    stand = run_stand_case(duration_s=6.0)
    assert stand["survived"], stand
    assert stand["max_tilt_deg"] < 10.0 and stand["min_pelvis_z_m"] > 0.70, stand

    walk = run_walk_csv_case(settle_steps=25, preview_s=0.16)
    assert walk["survived"], walk
    assert walk["max_tilt_deg"] < 10.0 and walk["min_pelvis_z_m"] > 0.70, walk
    assert walk["xy_displacement_m"] > 1.4, walk


def test_roban_full_controller_state_machine_closed_loop():
    """Verify full G1Controller (WholeBodyController) + HeftPolicy + self-collision gate + 500 Hz RobanPhysicsPlant."""
    require_asset("heft_roban_s17_10w_onnx")
    require_asset("roban_s17_mjcf_scene_rl")
    require_asset("roban_s17_mjcf_body")

    pol = HeftPolicy(preview_s=0.16)
    # Match tools/walking_benchmark.py ramp_mode='handoff' for unsupported ground MuJoCo (no gantry rope during RAMP)
    ctrl_cfg = copy.deepcopy(load_config("wbc_controller_roban_s17"))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.2
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = 0.0
    spec = load_robot_spec("robot_roban_s17_21dof")
    plant = RobanPhysicsPlant(cfg=pol.config, spec=spec)
    plant.reset()

    ctrl = WholeBodyController(pol, stage="ground", control="policy", cfg=ctrl_cfg, spec=spec, t_start_s=0.0)
    assert ctrl is not None and isinstance(ctrl, G1Controller)
    assert ctrl.n_joints == 21

    dt = 0.002  # 500 Hz
    decim = 10  # 50 Hz
    engaged = False
    disengaged = False
    safe_stopped = False
    seen_phases: set[str] = set()
    max_tilt = 0.0

    for k in range(int(10.0 / dt)):
        t_s = (k + 1) * dt
        st = plant.read_state(t_s)
        cmd = ctrl.command_tick(st, t_s)
        seen_phases.add(ctrl.phase)
        if k % decim == 0:
            ref = heft_default_reference(seq=k // decim, t_capture_s=t_s, t_host_publish_s=t_s, status="tracking", source="synthetic")
            if ctrl.phase == "STANCE" and not engaged and ctrl.alignment_status.passed:
                ctrl.request_engage()
                engaged = True
            elif ctrl.phase == "TRACK" and not disengaged and t_s >= 4.5:
                ctrl.request_disengage()
                disengaged = True
            elif ctrl.phase == "STANCE" and disengaged and not safe_stopped:
                ctrl.request_safe_stop(t_s)
                safe_stopped = True
            ctrl.policy_tick(st, ref, t_s)
        if cmd is not None:
            cmd.validate(n_joints=21)
            plant.step_command(cmd, n_substeps=1)
        if ctrl.phase in ("STANCE", "CLUTCH", "TRACK", "UNCLUTCH"):
            _, quat = plant.root_pose()
            max_tilt = max(max_tilt, float(np.degrees(tilt_rad_from_quat_wxyz(quat))))
        if safe_stopped and ctrl.is_safe_stop_done(t_s):
            break

    assert ctrl.damping_reason == "safe_stop", (ctrl.damping_reason, ctrl.events)
    assert {"RAMP", "STANCE", "CLUTCH", "TRACK", "UNCLUTCH", "SOFT_STOP", "DAMPING"} <= seen_phases, seen_phases
    assert max_tilt < 15.0, max_tilt
