"""Ported from tests/test_r5_g1_lowlevel.py (test_startup_pre_power_gates_and_two_stage_ramp_eliminates_self_collision)
(git 97c45ce + working tree 2026-11-11). Changes: run against both the new controller stance (robot spec
default_stance) and the old one (COMMON_DEFAULT_Q_29); the startup gate is exercised through
diagnose_startup_readiness here and through the controller in test_wbc_core_controller.py; NEW name-addressing test
and non-finite poses failing closed (review 2026-11-12).

wbc_core: two-stage RAMP planner and MuJoCo self-collision checker on the real hanging telemetry of 2026-11-11.
Kinematics only (no dynamics, no hardware)."""
from __future__ import annotations

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.ramp import RampPlan, build_ramp_plan
from g1_teleop.wbc_deploy.safety import diagnose_startup_readiness

from .conftest import require_asset

SPEC = load_robot_spec()
CFG = load_config("wbc_controller")
STANCE = SPEC.default_stance.copy()
LEGACY = np.array(CFG["alignment_feasibility"]["extra_stances"]["g1_imitation_common_default_q"]["values"])
J = SPEC.index
# real G1 hanging limp on the gantry (2026-11-11 telemetry, copied from the old test): left arm adducted against the
# left hip, left hip yaw twisted
REAL_HANGING_Q = np.array([
    0.2652, -0.2780, -1.20, 0.1355, 0.5054, -0.0199,
    0.1049, 0.1472, 1.0047, 0.2729, -0.5092, 0.0958,
    -0.4757, 0.0869, -0.0414,
    0.0232, -0.1539, 1.45, 1.4263, -0.7391, 0.2492, -0.3273,
    0.0796, -0.0542, -0.2810, 1.4428, 1.20, 0.0232, -0.3505,
])


def _peak_speed(plan: RampPlan) -> float:
    ts = np.linspace(0.0, plan.total_s, 400)
    qs = np.array([plan.evaluate(t)[0] for t in ts])
    return float(np.max(np.abs(np.diff(qs, axis=0)) / np.diff(ts)[:, None]))


@pytest.mark.parametrize("stance", [STANCE, LEGACY], ids=["spec_stance", "g1_imitation_stance"])
def test_two_stage_plan_on_real_hanging_telemetry(stance):
    plan = build_ramp_plan(REAL_HANGING_Q, stance, SPEC.lower, SPEC.upper, CFG["startup"])
    lr, rr = J("left_shoulder_roll_joint"), J("right_shoulder_roll_joint")
    assert plan.two_stage and plan.q_clear[lr] >= 0.45 and plan.q_clear[rr] <= -0.45
    assert _peak_speed(plan) <= CFG["startup"]["max_ramp_joint_speed_rad_s"] + 0.01
    q0, done0 = plan.evaluate(0.0)
    q1, done1 = plan.evaluate(plan.total_s)
    assert np.allclose(q0, REAL_HANGING_Q) and not done0 and done1 and np.allclose(q1, stance)
    assert np.allclose(plan.evaluate(plan.stage1_s)[0], plan.q_clear)


def test_plan_without_adduction_is_single_stage_and_respects_the_base_duration():
    q0 = LEGACY.copy()                                   # shoulder roll +-0.4: not adducted (threshold 0.3)
    plan = build_ramp_plan(q0, LEGACY, SPEC.lower, SPEC.upper, CFG["startup"])
    assert not plan.two_stage and plan.total_s == pytest.approx(CFG["startup"]["ramp_to_stance_s"])
    spec_plan = build_ramp_plan(STANCE, STANCE, SPEC.lower, SPEC.upper, CFG["startup"])
    assert spec_plan.two_stage                           # spec stance shoulder roll +-0.2 counts as adducted
    assert spec_plan.stage1_s == pytest.approx(CFG["startup"]["ramp_stage1_min_s"])


def test_planner_addresses_joints_by_name():
    rng = np.random.default_rng(4)
    perm = rng.permutation(29)
    names = tuple(SPEC.joint_names[i] for i in perm)
    a = build_ramp_plan(REAL_HANGING_Q, STANCE, SPEC.lower, SPEC.upper, CFG["startup"])
    b = build_ramp_plan(REAL_HANGING_Q[perm], STANCE[perm], SPEC.lower[perm], SPEC.upper[perm], CFG["startup"],
                        joint_names=names)
    assert np.allclose(b.q_clear, a.q_clear[perm]) and b.total_s == pytest.approx(a.total_s)
    with pytest.raises(ValueError):
        build_ramp_plan(REAL_HANGING_Q, STANCE, SPEC.lower, SPEC.upper, CFG["startup"],
                        joint_names=tuple(f"j{i}" for i in range(29)))


def _checker():
    pytest.importorskip("mujoco")
    require_asset(CFG["startup"]["self_collision_mjcf_asset"])
    from g1_teleop.wbc_deploy.self_collision import G1SelfCollisionChecker
    return G1SelfCollisionChecker.shared(CFG["startup"]["self_collision_mjcf_asset"])


def test_self_collision_checker_on_real_hanging_telemetry():
    checker = _checker()
    assert checker.contacts(STANCE) == [] and checker.contacts(LEGACY) == []
    init = {(a, b) for a, b, _ in checker.contacts(REAL_HANGING_Q)}
    assert ("left_hip_roll_link", "left_wrist_yaw_link") in init      # wrist resting against the hip
    for stance in (STANCE, LEGACY):
        plan = build_ramp_plan(REAL_HANGING_Q, stance, SPEC.lower, SPEC.upper, CFG["startup"])
        ok, rep = checker.verify_ramp_plan(plan)
        assert ok and rep["worst_new_penetration_m"] <= 0.003 and rep["worst_worsening_m"] <= 0.001, rep
    # direct path that sweeps the wrist through the hip is flagged
    bad_start = REAL_HANGING_Q.copy()
    bad_start[J("left_shoulder_roll_joint")] = 0.35
    for goal_base in (STANCE, LEGACY):
        bad_goal = goal_base.copy()
        bad_goal[J("left_shoulder_roll_joint")] = -0.35
        bad_goal[J("left_shoulder_yaw_joint")] = 1.45
        bad_goal[J("left_elbow_joint")] = 1.42
        ok_bad, rep_bad = checker.verify_ramp_plan(RampPlan(q0=bad_start, q_clear=bad_start, q_stance=bad_goal,
                                                            stage1_s=0.0, stage2_s=3.0))
        assert not ok_bad and rep_bad["violations"]


def test_startup_readiness_with_the_mujoco_checker():
    checker = _checker()
    lo, hi = SPEC.lower, SPEC.upper
    fault, plan, detail = diagnose_startup_readiness(REAL_HANGING_Q, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                                     joint_names=SPEC.joint_names, collision_checker=checker)
    assert fault is None and detail["ramp_two_stage"] and detail["ramp_collision"]["violations"] == []
    twisted = STANCE.copy()
    twisted[J("left_hip_yaw_joint")] = -1.9053
    fault, _, detail = diagnose_startup_readiness(twisted, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                                  joint_names=SPEC.joint_names, collision_checker=checker)
    assert fault == "startup_pose_unsafe"
    assert detail["joints_exceeding_deviation_gate"][0]["joint"] == "left_hip_yaw_joint"
    swing = np.zeros(29)
    swing[0] = 1.4
    fault, _, _ = diagnose_startup_readiness(STANCE, swing, STANCE, lo, hi, CFG["startup"],
                                             joint_names=SPEC.joint_names, collision_checker=checker)
    assert fault == "startup_motion_unsafe"
    fault, _, detail = diagnose_startup_readiness(twisted, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                                  joint_names=SPEC.joint_names, check_collision=False)
    assert fault == "startup_pose_unsafe" and detail["ramp_collision"] is None


def test_checker_fails_closed_on_non_finite_poses():
    checker = _checker()
    bad = STANCE.copy()
    bad[J("left_elbow_joint")] = np.nan
    with pytest.raises(ValueError):
        checker.contacts(bad)                             # MuJoCo finds no contact in a NaN pose: not a pass
    ok, rep = checker.verify_ramp_plan(RampPlan(q0=bad, q_clear=bad, q_stance=STANCE, stage1_s=0.0, stage2_s=3.0))
    assert not ok and rep["violations"] == [{"kind": "nonfinite_pose"}]
    ok, rep = checker.verify_ramp_plan(RampPlan(q0=STANCE, q_clear=STANCE, q_stance=STANCE, stage1_s=0.0,
                                                stage2_s=3.0))
    assert ok and str(rep["worst_new_penetration_m"]) == "0.0"           # not "-0.0"


def test_wrist_joints_may_start_anywhere_in_range_other_joints_keep_the_gate():
    """2026-11-16 gantry: refused starts with wrist roll 1.55-1.97 rad (hands twisted while limp). Wrists now home in
    the RAMP (per-joint gate = mechanical range + 0.08 rad); shoulder yaw 1.70 rad is still refused."""
    checker = _checker()
    lo, hi = SPEC.lower, SPEC.upper
    q = STANCE.copy()                     # arms hanging near the stance, only the forearms twisted (04:13 case)
    q[J("left_wrist_roll_joint")] = 1.6724
    q[J("right_wrist_roll_joint")] = 1.5485
    fault, plan, detail = diagnose_startup_readiness(q, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                                     joint_names=SPEC.joint_names, collision_checker=checker)
    assert fault is None, detail
    # the self-collision check still guards the wider gate: the 2026-11-11 limp pose with the left hand pressed
    # into the hip (REAL_HANGING_Q, wrist roll twisted) is refused as an initial deep collision
    deep = REAL_HANGING_Q.copy()
    deep[J("left_wrist_roll_joint")] = 1.6724
    fault_d, _, detail_d = diagnose_startup_readiness(deep, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                                      joint_names=SPEC.joint_names, collision_checker=checker)
    assert fault_d == "startup_self_collision_risk"
    assert detail_d["joints_exceeding_deviation_gate"] == []
    assert detail["ramp_collision"]["violations"] == []
    assert plan.total_s >= 1.6724 / CFG["startup"]["max_ramp_joint_speed_rad_s"]      # speed-bounded homing
    q2 = q.copy()
    q2[J("right_wrist_roll_joint")] = -1.9651                                         # 04:11 value, in range
    assert diagnose_startup_readiness(q2, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                      joint_names=SPEC.joint_names, collision_checker=checker)[0] is None
    q3 = q.copy()
    q3[J("right_shoulder_pitch_joint")] = -1.70                                       # not exempt: still refused
    fault, _, detail = diagnose_startup_readiness(q3, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                                  joint_names=SPEC.joint_names, check_collision=False)
    assert fault == "startup_pose_unsafe"
    assert [b["joint"] for b in detail["joints_exceeding_deviation_gate"]] == ["right_shoulder_pitch_joint"]
    assert detail["joints_exceeding_deviation_gate"][0]["limit_rad"] == 1.5
    q3[J("right_shoulder_pitch_joint")] = q[J("right_shoulder_pitch_joint")]
    q3[J("right_shoulder_yaw_joint")] = 1.70          # 2026-11-18 operator decision: shoulder yaw exempt like wrists
    fault, _, detail = diagnose_startup_readiness(q3, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                                  joint_names=SPEC.joint_names, check_collision=False)
    assert detail["joints_exceeding_deviation_gate"] == []
    q4 = q.copy()
    q4[J("left_wrist_roll_joint")] = 2.2                                              # past range + margin
    fault, _, detail = diagnose_startup_readiness(q4, np.zeros(29), STANCE, lo, hi, CFG["startup"],
                                                  joint_names=SPEC.joint_names, check_collision=False)
    assert fault == "startup_pose_unsafe" and detail["joints_exceeding_deviation_gate"][0]["limit_rad"] == 2.05
    bad_cfg = dict(CFG["startup"], max_initial_stance_deviation_rad_per_joint={"no_such_joint": 1.0})
    with pytest.raises(ValueError, match="unknown joint"):
        diagnose_startup_readiness(STANCE, np.zeros(29), STANCE, lo, hi, bad_cfg, joint_names=SPEC.joint_names,
                                   check_collision=False)


# Real measured pose refused on 2026-11-18 00:26:59 (real_ground_sonic_p025_stats_20261118_002659.json): left arm
# hung against the body with twisted shoulder yaw (-1.4222 rad); old stage 1 pitched forward prematurely and hit
# left_hip_pitch_link vs left_wrist_yaw_link by 4.53 mm at u=0.05.
POSE_20261118_002659 = np.array([
    -0.066, -0.0326, 0.2072, -0.0109, 0.0786, 0.127,
    -0.0357, -0.0445, 0.1205, -0.0904, 0.0453, -0.0071,
    0.2932, 0.054, -0.0192,
    0.0844, -0.05, -1.4222, 1.4808, -1.1289, 0.231, 0.1738,
    0.0322, -0.1658, 1.4162, 1.5016, 1.822, 0.0024, -0.2217,
])


def test_20261118_002659_pose_clears_via_abduction_first_and_untwists_cleanly():
    checker = _checker()
    lo, hi = SPEC.lower, SPEC.upper
    lp, lr, ly = J("left_shoulder_pitch_joint"), J("left_shoulder_roll_joint"), J("left_shoulder_yaw_joint")
    for stance in (STANCE, LEGACY):
        fault, plan, detail = diagnose_startup_readiness(
            POSE_20261118_002659, np.zeros(29), stance, lo, hi, CFG["startup"],
            joint_names=SPEC.joint_names, collision_checker=checker,
        )
        assert fault is None, detail
        col = detail["ramp_collision"]
        assert col["violations"] == [] and col["worst_new_penetration_m"] == 0.0 and col["worst_worsening_m"] == 0.0
        # Stage 1 abducts shoulder_roll without prematurely swinging shoulder_pitch forward into the thigh
        assert plan.q_clear[lr] >= CFG["startup"]["arm_clearance_roll_rad"]
        assert plan.q_clear[lp] == pytest.approx(POSE_20261118_002659[lp])
        # Twisted arm stays abducted while untwisting in stage 2, then closes cleanly in stage 3
        assert plan.stage3_s > 0.0 and plan.q_untwist is not None and plan.q_untwist[lr] == pytest.approx(plan.q_clear[lr])
        assert _peak_speed(plan) <= CFG["startup"]["max_ramp_joint_speed_rad_s"] + 0.01
        assert np.allclose(plan.evaluate(plan.stage1_s)[0], plan.q_clear)
        assert np.allclose(plan.evaluate(plan.stage1_s + plan.stage2_s)[0], plan.q_untwist)
        assert np.allclose(plan.evaluate(plan.total_s)[0], stance)

    # Twisted arm starting in [arm_adducted_threshold_rad, arm_clearance_roll_rad) also clears outward before closing
    mild_twist = STANCE.copy()
    mild_twist[lp], mild_twist[lr], mild_twist[ly], mild_twist[J("left_elbow_joint")] = 0.22, 0.35, -1.34, 0.96
    fault_m, plan_m, detail_m = diagnose_startup_readiness(
        mild_twist, np.zeros(29), STANCE, lo, hi, CFG["startup"],
        joint_names=SPEC.joint_names, collision_checker=checker,
    )
    assert fault_m is None, detail_m
    assert plan_m.two_stage and plan_m.q_clear[lr] >= CFG["startup"]["arm_clearance_roll_rad"] and plan_m.stage3_s > 0.0
