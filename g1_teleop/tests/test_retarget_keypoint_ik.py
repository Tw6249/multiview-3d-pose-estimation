"""Ported from tests/test_s45c_keypoint_ik.py and tests/test_ik_observation_gate.py (git 97c45ce + working tree
2026-11-11). Changes: contract Skeleton3D / RobotReference API, G1 only, operator calibration needs standing frames
(squat after standing), new left/right, mirror, status, determinism and floor-offset tests.

Keypoint-IK baseline retargeter (retargeting/keypoint_ik.py) on synthetic skeletons: statuses, left/right
correctness, mirror equivariance, limits, determinism / causality, held data, arm freeze, floor offset, wrist option,
self-collision. Vision runtime (mink)."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

mink = pytest.importorskip("mink")
mujoco = pytest.importorskip("mujoco")

from g1_teleop.config import load_config                                        # noqa: E402
from g1_teleop.contracts.keypoints import KP, mirror_points_y                   # noqa: E402
from g1_teleop.contracts.messages import N_JOINTS                               # noqa: E402
from g1_teleop.contracts.robot_spec import load_robot_spec                      # noqa: E402
from g1_teleop.retargeting.interfaces import Retargeter                         # noqa: E402
from g1_teleop.retargeting.keypoint_ik import KeypointIKRetargeter, retarget_skeletons  # noqa: E402
from g1_teleop.retargeting.robot_model import load_kinematic_model              # noqa: E402

from .conftest import require_asset                                             # noqa: E402
from .test_retarget_synthetic_pose import human_pose, sequence, skeleton, still  # noqa: E402

FPS = 30.0
SPEC = load_robot_spec()
N_CAL = 16                       # frames until the operator calibration completes (0.5 s at 30 Hz, inclusive)


@pytest.fixture(scope="module")
def model():
    require_asset("g1_mjcf_sonic_scene43")
    require_asset("g1_mjcf_sonic_body")
    return load_kinematic_model(load_config("retarget_keypoint_ik")["robot"], SPEC)


@pytest.fixture(scope="module")
def rt(model):
    return KeypointIKRetargeter(model=model)


def _variant(model, **changes):
    cfg = copy.deepcopy(load_config("retarget_keypoint_ik"))
    for path, value in changes.items():
        d = cfg
        keys = path.split("__")
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = value
    return KeypointIKRetargeter(cfg, model=model)


def _j(name):
    return 7 + SPEC.index(name)


def _body(model, q, name):
    d = mujoco.MjData(model)
    d.qpos[:] = q
    mujoco.mj_kinematics(model, d)
    return d.xpos[model.body(name).id].copy()


def test_protocol_and_status_transitions(rt):
    assert isinstance(rt, Retargeter) and rt.name == "keypoint_ik"
    out = retarget_skeletons(sequence(still(40)), rt)
    st = list(out["status"])
    assert st[:N_CAL] == ["calibrating"] * N_CAL and set(st[N_CAL:]) == {"tracking"}
    for r in out["references"]:
        r.validate()
        assert r.source == "keypoint_ik" and math.isnan(r.t_host_publish_s)
        assert np.all(r.joint_pos_rad >= SPEC.lower) and np.all(r.joint_pos_rad <= SPEC.upper)
    cal = out["references"][0]
    assert np.allclose(cal.joint_pos_rad, rt.posture_q) and np.all(cal.joint_vel_rad_s == 0.0)
    assert np.allclose(cal.root_pos_m, [0.0, 0.0, rt.pelvis_rest_z])
    assert any("blend" in h for h in out["held"][N_CAL:]) and "blend" not in out["held"][-1]
    assert out["references"][-1].t_capture_s == pytest.approx(40 / FPS)


def test_lost_skeleton_holds_the_pose_without_velocity(rt):
    pts = still(60)
    pts[45:52, KP["left_hip"]] = np.nan                     # trunk missing -> tracking_state LOST
    out = retarget_skeletons(sequence(pts), rt)
    assert all(out["status"][45:52] == "no_valid_reference")
    held = out["references"][44]
    for r in out["references"][45:52]:
        r.validate()
        assert np.array_equal(r.to_q36(), held.to_q36()) and np.all(r.to_dq35() == 0.0)
    assert out["status"][52] == "tracking"
    assert rt.last_diagnostics.status == "tracking"


def test_raising_the_left_arm_moves_the_left_shoulder_not_the_right(rt):
    """重构方案 §6.3.3 left/right check. Measured 2026-11-11: left shoulder roll +1.38 rad, right arm joints <= 0.0044
    rad, waist / legs <= 0.0014 rad (coupling through the shared IK and the posture task)."""
    frames = []
    for k in range(90):
        w = float(np.clip((k - 30) / 30.0, 0.0, 1.0))
        d = (1 - w) * np.array([0.05, 0.15, -0.98]) + w * np.array([0.0, 1.0, 0.0])
        f = d if w > 0.99 else np.array([0.85 * (1 - w), w, -0.52 * (1 - w)])
        frames.append(human_pose(l_arm_dir=d, l_forearm_dir=f))
    q_raise = retarget_skeletons(sequence(np.array(frames)), rt)["q36"][-1]
    q_rest = retarget_skeletons(sequence(still(90)), rt)["q36"][-1]
    dq = q_raise[7:] - q_rest[7:]
    assert dq[SPEC.index("left_shoulder_roll_joint")] > 1.0
    assert np.max(np.abs(dq[SPEC.group_indices("right_arm")])) < 0.02
    assert np.max(np.abs(dq[SPEC.group_indices("right_wrist")])) < 0.02
    hand = _body(rt.model, q_raise, "left_wrist_yaw_link") - _body(rt.model, q_raise, "left_shoulder_roll_link")
    assert hand[1] > 0.8 * np.linalg.norm(hand)              # the robot's LEFT hand points to +Y (left)


def test_t_pose_and_squat_geometry(rt):
    q_t = retarget_skeletons(sequence(still(60, t_pose=True)), rt)["q36"][-1]
    for s, sign in (("left", 1.0), ("right", -1.0)):
        arm = _body(rt.model, q_t, f"{s}_wrist_yaw_link") - _body(rt.model, q_t, f"{s}_shoulder_roll_link")
        assert math.degrees(math.acos(sign * arm[1] / np.linalg.norm(arm))) < 15.0
        shank = _body(rt.model, q_t, f"{s}_ankle_pitch_link") - _body(rt.model, q_t, f"{s}_knee_link")
        assert math.degrees(math.acos(-shank[2] / np.linalg.norm(shank))) < 3.0
    seq = list(still(40)) + [human_pose(squat_depth_m=min(0.25, 0.01 * k)) for k in range(40)]
    out = retarget_skeletons(sequence(np.array(seq)), rt)
    stand, squat = out["q36"][39], out["q36"][-1]
    assert out["status"][-1] == "tracking"
    assert squat[_j("left_knee_joint")] > stand[_j("left_knee_joint")] + 0.4 and squat[2] < stand[2] - 0.1


def _mirror_q36(q):
    out = q.copy()
    out[1] *= -1.0
    out[3:7] = q[3:7] * np.array([1.0, -1.0, 1.0, -1.0])
    out[7:] = SPEC.mirror(q[7:])
    return out


def test_mirrored_skeleton_gives_the_mirrored_robot_pose(rt, model):
    """mirror_points_y(skeleton) -> spec.mirror(q) (root: y -> -y, quat (w, -x, y, -z)).
    Tolerances (measured 2026-11-11): static asymmetric pose 4.8e-8 rad -> assert 1e-6; the residual comes from the
    MJCF, whose left/right body offsets differ by up to 1e-5 m (e.g. shoulder offset y +0.14680818 / -0.14679818).
    Moving sequence without self-collision avoidance 7.5e-8 rad -> assert 1e-6. With the default self-collision
    limit 3.8e-3 rad -> assert 1e-2: the mesh-distance defect documented in configs/retarget_keypoint_ik.json acts
    on the left shoulder only (torso vs left_shoulder_yaw_link reports 0.0 at the posture default)."""
    pose = human_pose(l_arm_dir=[0.3, 0.6, -0.5], l_forearm_dir=[0.9, 0.2, 0.3], r_arm_dir=[0.1, -0.2, -0.95],
                      r_forearm_dir=[0.7, 0.0, -0.7], torso_yaw_rad=0.2, l_foot_offset_m=[0.15, 0.03, 0.0])
    P = np.repeat(pose[None], 75, axis=0)
    moving = np.array([human_pose(l_arm_dir=[0.2, 0.4 + 0.18 * math.sin(2 * math.pi * k / 60), -0.6],
                                  r_arm_dir=[0.0, -0.2, -0.9], torso_yaw_rad=0.09 * math.sin(2 * math.pi * k / 60),
                                  squat_depth_m=0.05 * (1 + 0.6 * math.sin(2 * math.pi * k / 60)),
                                  l_foot_offset_m=[0.06 * math.sin(2 * math.pi * k / 60), 0.0, 0.0])
                       for k in range(120)])
    nocol = _variant(model, self_collision_avoidance__enabled=False)
    for retargeter, points, tol in ((rt, P, 1e-6), (nocol, moving, 1e-6), (rt, moving, 1e-2)):
        a = retarget_skeletons(sequence(points), retargeter)
        b = retarget_skeletons(sequence(mirror_points_y(points)), retargeter)
        assert list(a["status"]) == list(b["status"])
        trk = a["status"] == "tracking"
        err_j = np.max(np.abs(np.array([_mirror_q36(q) for q in a["q36"][trk]])[:, 7:] - b["q36"][trk][:, 7:]))
        err_r = np.max(np.abs(np.array([_mirror_q36(q) for q in a["q36"][trk]])[:, :7] - b["q36"][trk][:, :7]))
        assert err_j < tol and err_r < max(tol, 1e-6), (tol, err_j, err_r)


def test_joint_limits_hold_for_extreme_poses(rt):
    frames = []
    for k in range(150):
        s = math.sin(2 * math.pi * k / 50)
        frames.append(human_pose(l_arm_dir=[0, 0.2, 1.0], r_arm_dir=[1.0, -s, 0.3], l_forearm_dir=[-1, 0, 0.5],
                                 squat_depth_m=0.2 * (1 + s), torso_pitch_rad=0.8 * s, torso_roll_rad=0.4,
                                 torso_yaw_rad=1.2 * s, l_foot_offset_m=[0.3 * s, 0.2, 0.0]))
    frames = list(still(30)) + frames
    out = retarget_skeletons(sequence(np.array(frames)), rt)
    j = out["q36"][:, 7:]
    assert np.all(j >= SPEC.lower) and np.all(j <= SPEC.upper)
    assert np.all(np.isfinite(out["q36"])) and np.all(np.isfinite(out["dq35"]))
    assert np.sum((j <= SPEC.lower + 1e-6) | (j >= SPEC.upper - 1e-6)) > 0       # the poses do reach limits


def test_deterministic_and_causal(rt, model):
    frames = np.array([human_pose(l_arm_dir=[0.3 * math.sin(k / 9), 0.4, -0.8], squat_depth_m=0.1 * abs(math.sin(k / 15)),
                                  torso_yaw_rad=0.3 * math.sin(k / 20), root_xy_m=[0.01 * k, 0.0])
                       for k in range(90)])
    a = retarget_skeletons(sequence(frames), rt)
    b = retarget_skeletons(sequence(frames), rt)                     # same instance after reset()
    c = retarget_skeletons(sequence(frames), KeypointIKRetargeter(model=model))
    prefix = retarget_skeletons(sequence(frames[:60]), rt)
    assert np.array_equal(a["q36"], b["q36"]) and np.array_equal(a["dq35"], b["dq35"])
    assert np.array_equal(a["q36"], c["q36"])
    assert np.array_equal(a["q36"][:60], prefix["q36"])             # no future frame changes the past


def test_missing_limb_is_held_and_unsupported_points_are_missing(rt):
    pts = still(60)
    pts[50:, KP["left_elbow"]] = np.nan
    out = retarget_skeletons(sequence(pts), rt)
    assert out["status"][55] == "tracking" and "left_upper" in out["held"][55] and "left_fore" in out["held"][55]
    sk = sequence(still(60))
    for s in sk[50:]:
        s.n_views[KP["right_knee"]] = 0                              # valid but not triangulated (filter hold)
        s.reproj_px[KP["right_knee"]] = np.nan
    rt.reset()
    for s in sk:
        rt.step(s)
    assert "right_thigh" in rt.last_diagnostics.held_groups


def test_velocity_is_a_backward_difference(rt):
    frames = np.array([human_pose(root_xy_m=[0.02 * max(0, k - 30), 0.0]) for k in range(60)])
    out = retarget_skeletons(sequence(frames), rt)
    q, dq = out["q36"], out["dq35"]
    k = 50
    assert np.allclose(dq[k, :3], (q[k, :3] - q[k - 1, :3]) * FPS, atol=1e-9)
    assert np.allclose(dq[k, 6:], (q[k, 7:] - q[k - 1, 7:]) * FPS, atol=1e-9)
    assert dq[k, 0] == pytest.approx(0.02 * FPS * rt.scale, rel=0.05)    # scaled human speed


def test_arm_freeze_keeps_the_bad_arm_and_moves_the_rest(rt):
    pts = still(50)
    out = retarget_skeletons(sequence(pts), rt)
    prev = out["q36"][-1]
    ra = [_j(n) for n in SPEC.groups["right_arm"] + SPEC.groups["right_wrist"]]
    for k in range(50, 57):
        bad = human_pose(root_xy_m=[0.02 * (k - 49), 0.0])
        bad[KP["right_wrist"]] += [1.0, 0.0, 0.0]                    # forearm length outlier
        ref = rt.step(skeleton(bad, (k + 1) / FPS, seq=k))
        q = ref.to_q36()
        assert ref.status == "tracking" and "right_arm_quality_arm_freeze" in rt.last_diagnostics.held_groups
        assert np.allclose(q[ra], prev[ra], atol=1e-8) and np.max(np.abs(ref.joint_vel_rad_s[ra[0] - 7:])) < 1e-6
    assert q[0] > prev[0] + 0.02                                     # the root kept moving
    rt.step(skeleton(human_pose(root_xy_m=[0.16, 0.0]), 58 / FPS, seq=57))
    assert "right_arm_quality_arm_freeze" not in rt.last_diagnostics.held_groups


def test_floor_offset_is_removed_from_the_root_height(rt, model):
    lifted = still(60)
    lifted[..., 2] += 0.03
    base = retarget_skeletons(sequence(still(60)), rt)["q36"][-1]
    a = retarget_skeletons(sequence(lifted), rt)["q36"][-1]
    assert rt.calibration.result.floor_offset_m == pytest.approx(0.03, abs=2e-5)
    assert a[2] == pytest.approx(base[2], abs=1e-6)
    old = retarget_skeletons(sequence(lifted), _variant(model, apply_floor_offset=False))["q36"][-1]
    assert old[2] == pytest.approx(base[2] + 0.03, abs=1e-4)          # S45c behaviour: robot lifted by the offset


def _flip_hands(retargeter):
    P = still(60, t_pose=True)
    Q = P.copy()
    for s in ("left", "right"):
        Q[45:, [KP[f"{s}_index_mcp"], KP[f"{s}_pinky_mcp"]]] = P[45:, [KP[f"{s}_pinky_mcp"], KP[f"{s}_index_mcp"]]]
    a, b = (retarget_skeletons(sequence(x), retargeter)["q36"][-1] for x in (P, Q))
    arm = [_j(n) for n in SPEC.groups["left_arm"] + SPEC.groups["right_arm"]]
    wrist = [_j(n) for n in SPEC.groups["left_wrist"] + SPEC.groups["right_wrist"]]
    return np.degrees(np.abs(a[arm] - b[arm])).max(), np.degrees(np.abs(a[wrist] - b[wrist])).max()


def test_hand_orientation_ignored_by_default_and_optional_wrist_solve_moves_only_wrists(rt, model):
    assert max(_flip_hands(rt)) < 1e-6
    with pytest.raises(ValueError):
        _variant(model, wrist_iterations=5)                         # arm_freeze needs untracked wrists
    arm, wrist = _flip_hands(_variant(model, wrist_iterations=5, arm_gate__mode="off"))
    assert arm < 5.0 and wrist > 10.0                               # S45c measured <= 2.2 deg arm change


def test_crossed_wrists_do_not_penetrate_the_trunk(rt):
    pts0 = human_pose()
    cross = pts0.copy()
    cross[KP["left_wrist"]] = pts0[KP["right_hip"]] + [0.05, 0.0, 0.05]
    cross[KP["right_wrist"]] = pts0[KP["left_hip"]] + [0.05, 0.0, 0.05]
    cross[KP["left_elbow"]] = 0.5 * (pts0[KP["left_shoulder"]] + cross[KP["left_wrist"]]) + [0.10, 0.0, 0.0]
    cross[KP["right_elbow"]] = 0.5 * (pts0[KP["right_shoulder"]] + cross[KP["right_wrist"]]) + [0.10, 0.0, 0.0]
    frames = [(1.0 - w) * pts0 + w * cross for w in np.clip((np.arange(80) - 30) / 25.0, 0.0, 1.0)]
    out = retarget_skeletons(sequence(np.array(frames)), rt)
    d = mujoco.MjData(rt.model)
    d.qpos[:] = out["q36"][-1]
    mujoco.mj_forward(rt.model, d)
    deep = [d.contact[i].dist for i in range(d.ncon)
            if d.contact[i].geom1 != 0 and d.contact[i].geom2 != 0 and d.contact[i].dist < -0.008]
    assert out["status"][-1] == "tracking" and not deep


def test_bad_inputs_raise(rt):
    rt.reset()
    sk = skeleton(human_pose(), 0.0)
    rt.step(sk)
    with pytest.raises(ValueError):
        rt.step(skeleton(human_pose(), 0.0))
    bad = skeleton(human_pose(), 1.0)
    bad.points_m = np.zeros((26, 3))
    with pytest.raises(ValueError):
        rt.step(bad)
    assert N_JOINTS == SPEC.n == 29
