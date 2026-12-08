"""GmrRetargeter (retargeting/gmr_backend.py) on synthetic skeletons: protocol and statuses, standing (robot-zero arm
posture -> near-zero arm joints, feet on the floor), left-arm raise, mirror equivariance, default position-only hands
(wrists held at the posture), unknown hand orientation -> no rotation task (6D-hand variant), rotation weights x
orientation quality, joint limits, per-frame velocity box, held limbs, LOST hold, shared arm observation gate, elbow
branch (hyperextension bound + measured elbow angle task), determinism / causality, velocity = backward difference,
GMR-style root_relative scaling. Synthetic inputs only (g1_teleop/tests/test_retarget_synthetic_pose.py), never a
perception substitute. Vision runtime (mink)."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

mink = pytest.importorskip("mink")
mujoco = pytest.importorskip("mujoco")

from g1_teleop.config import load_config                                                    # noqa: E402
from g1_teleop.contracts.keypoints import KP, mirror_points_y                              # noqa: E402
from g1_teleop.contracts.robot_spec import load_robot_spec                                 # noqa: E402
from g1_teleop.retargeting.gmr_backend import (GmrRetargeter, load_effective_config,       # noqa: E402
                                               retarget_skeletons_gmr)
from g1_teleop.retargeting.interfaces import Retargeter                                    # noqa: E402
from g1_teleop.retargeting.robot_model import load_kinematic_model                          # noqa: E402

from .conftest import require_asset                                                        # noqa: E402
from .test_retarget_synthetic_pose import human_pose, sequence, skeleton, still            # noqa: E402

FPS = 30.0
SPEC = load_robot_spec()
N_CAL = 16                     # frames until the operator calibration completes (0.5 s at 30 Hz, inclusive)
ARMS = np.r_[SPEC.group_indices("left_arm"), SPEC.group_indices("left_wrist"), SPEC.group_indices("right_arm"),
             SPEC.group_indices("right_wrist")]


@pytest.fixture(scope="module")
def model():
    require_asset("g1_mjcf_sonic_scene43")
    require_asset("g1_mjcf_sonic_body")
    return load_kinematic_model(load_effective_config()["shared"]["robot"], SPEC)


@pytest.fixture(scope="module")
def rt(model):
    return GmrRetargeter(model=model)


def _variant(model, **changes):
    cfg = copy.deepcopy(load_config("retarget_gmr"))
    for path, value in changes.items():
        d = cfg
        keys = path.split("__")
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
    return GmrRetargeter(cfg, model=model)


def _j(name):
    return 7 + SPEC.index(name)


def _fk(model, q):
    d = mujoco.MjData(model)
    d.qpos[:] = q
    mujoco.mj_kinematics(model, d)
    return d


def _sole_z(rt_, q):
    d = _fk(rt_.model, q)
    out = {}
    for s in ("left", "right"):
        b = rt_.model.body(f"{s}_ankle_roll_link").id
        out[s] = (d.xpos[b] + rt_.geom.sole_local[s] @ d.xmat[b].reshape(3, 3).T)[:, 2]
    return out


def robot_zero_arm_pose(model, pelvis_rest_z):
    """Standing human whose arms mirror the G1 arm zero posture: upper arm vertical (robot_model's virtual upper arm
    at q = 0), forearm along the G1 forearm at q = 0 (horizontal, forward: the G1 elbow zero is a 90 deg bend), hand
    in the neutral handshake orientation of HAND_AXES_IN_LINK (index MCP on the +Z_link side, palm medial)."""
    q = np.zeros(model.nq)
    q[2], q[3] = pelvis_rest_z, 1.0
    d = _fk(model, q)
    x = lambda n: d.xpos[model.body(n).id].copy()                                     # noqa: E731
    p = human_pose()
    for s in ("left", "right"):
        fore = x(f"{s}_wrist_yaw_link") - x(f"{s}_elbow_link")
        fore /= np.linalg.norm(fore)
        R = d.xmat[model.body(f"{s}_wrist_yaw_link").id].reshape(3, 3)
        el = p[KP[f"{s}_shoulder"]] + 0.29 * np.array([0.0, 0.0, -1.0])
        wr = el + 0.26 * fore
        p[KP[f"{s}_elbow"]], p[KP[f"{s}_wrist"]] = el, wr
        p[KP[f"{s}_index_mcp"]] = wr + 0.08 * R[:, 0] + 0.025 * R[:, 2]
        p[KP[f"{s}_pinky_mcp"]] = wr + 0.08 * R[:, 0] - 0.025 * R[:, 2]
    return p


def test_protocol_and_status_transitions(rt):
    assert isinstance(rt, Retargeter) and rt.name == "gmr"
    out = retarget_skeletons_gmr(sequence(still(40)), rt)
    st = list(out["status"])
    assert st[:N_CAL] == ["calibrating"] * N_CAL and set(st[N_CAL:]) == {"tracking"}
    for r in out["references"]:
        r.validate()
        assert r.source == "gmr" and math.isnan(r.t_host_publish_s)
        assert np.all(r.joint_pos_rad >= SPEC.lower) and np.all(r.joint_pos_rad <= SPEC.upper)
    cal = out["references"][0]
    assert np.allclose(cal.joint_pos_rad, rt.posture_q) and np.all(cal.joint_vel_rad_s == 0.0)
    assert np.allclose(cal.root_pos_m, [0.0, 0.0, rt.pelvis_rest_z])
    assert any("blend" in h for h in out["held"][N_CAL:]) and "blend" not in out["held"][-1]
    assert rt.scale == pytest.approx(rt.geom.robot_leg_length_m / (0.43 + 0.42), rel=1e-3)   # synthetic legs


def test_standing_robot_zero_arm_posture_gives_near_zero_arm_joints_and_feet_on_floor(rt, model):
    """Measured 2026-11-12 / 2026-11-13: max |arm + wrist joint| < 0.02 rad with default self-collision limit, < 0.006
    (0.0052 rad) without it, < 1e-3 without posture_cost and leg_reach_scale = 1.0. With default leg_reach_scale = 0.982
    (2026-11-13), vertical human legs map onto ~0.30 rad symmetric G1 knee bend (0.38 rad on live standing) while all 8
    sole corners stay on z = 0; with leg_reach_scale = 1.0, leg joints stay near 0 (<= 0.02 rad)."""
    pts = np.repeat(robot_zero_arm_pose(model, rt.pelvis_rest_z)[None], 60, axis=0)
    out = retarget_skeletons_gmr(sequence(pts), rt)
    q = out["q36"][-1]
    assert out["status"][-1] == "tracking"
    assert np.max(np.abs(q[7:][ARMS])) < 0.02 and np.max(np.abs(q[19:22])) < 0.02
    assert 0.28 < q[_j("left_knee_joint")] < 0.45
    assert abs(q[_j("left_knee_joint")] - q[_j("right_knee_joint")]) < 0.01
    for s, z in _sole_z(rt, q).items():
        assert np.max(np.abs(z)) < 0.005, (s, z)                # both feet flat on the floor
    rt_r1 = _variant(model, leg_reach_scale=1.0)
    q_r1 = retarget_skeletons_gmr(sequence(pts), rt_r1)["q36"][-1]
    assert np.max(np.abs(q_r1[7:19])) < 0.02
    for s, z in _sole_z(rt_r1, q_r1).items():
        assert np.max(np.abs(z)) < 0.005, (s, z)
    q_nc = retarget_skeletons_gmr(sequence(pts), _variant(model, self_collision_enabled=False))["q36"][-1]
    assert np.max(np.abs(q_nc[7:][ARMS])) < 0.006                  # posture-task + 0.004 rad pelvis pitch
    q_gmr = retarget_skeletons_gmr(sequence(pts), _variant(model, self_collision_enabled=False,
                                                           posture_cost=0.0, leg_reach_scale=1.0))["q36"][-1]
    assert np.max(np.abs(q_gmr[7:][ARMS])) < 1e-3


def test_raising_the_left_arm_moves_the_left_shoulder_not_the_right(rt):
    """重构方案 §6.3.3. Measured 2026-11-11: left shoulder roll +1.31 rad; right arm <= 0.0018 rad, right wrist <= 0.0036
    rad, legs <= 0.0005 rad, waist <= 0.002 rad."""
    frames = []
    for k in range(90):
        w = float(np.clip((k - 30) / 30.0, 0.0, 1.0))
        d = (1 - w) * np.array([0.05, 0.15, -0.98]) + w * np.array([0.0, 1.0, 0.0])
        f = d if w > 0.99 else np.array([0.85 * (1 - w), w, -0.52 * (1 - w)])
        frames.append(human_pose(l_arm_dir=d, l_forearm_dir=f))
    q_raise = retarget_skeletons_gmr(sequence(np.array(frames)), rt)["q36"][-1]
    q_rest = retarget_skeletons_gmr(sequence(still(90)), rt)["q36"][-1]
    dq = q_raise[7:] - q_rest[7:]
    assert dq[SPEC.index("left_shoulder_roll_joint")] > 1.0
    assert np.max(np.abs(dq[SPEC.group_indices("right_arm")])) < 0.02
    assert np.max(np.abs(dq[SPEC.group_indices("right_wrist")])) < 0.02
    d = _fk(rt.model, q_raise)
    hand = d.xpos[rt.model.body("left_wrist_yaw_link").id] - d.xpos[rt.model.body("left_shoulder_roll_link").id]
    assert hand[1] > 0.8 * np.linalg.norm(hand)                 # the robot's LEFT hand points to +Y (left)


def _mirror_q36(q):
    out = q.copy()
    out[1] *= -1.0
    out[3:7] = q[3:7] * np.array([1.0, -1.0, 1.0, -1.0])
    out[7:] = SPEC.mirror(q[7:])
    return out


def _mirror_error(retargeter, points):
    a = retarget_skeletons_gmr(sequence(points), retargeter)
    b = retarget_skeletons_gmr(sequence(mirror_points_y(points)), retargeter)
    assert list(a["status"]) == list(b["status"])
    trk = a["status"] == "tracking"
    m = np.array([_mirror_q36(q) for q in a["q36"][trk]])
    return float(np.max(np.abs(m[:, 7:] - b["q36"][trk][:, 7:]))), float(np.max(np.abs(m[:, :7] - b["q36"][trk][:, :7])))


def test_mirrored_skeleton_gives_the_mirrored_robot_pose(rt, model):
    """mirror_points_y(skeleton) -> spec.mirror(q) incl. the wrists (hand frames and HAND_AXES_IN_LINK are mirrored by
    contract). Without the self-collision limit the GMR IK is equivariant: measured 2026-11-11 2.5e-7 rad (moving
    sequence) -> assert 1e-6. With the default limit (native CCD) the measured error is 3.6e-3 rad (moving) and
    1.0e-2 rad (static asymmetric pose; libccd: 4.8e-3): the mesh-distance defect of configs/retarget_keypoint_ik.json
    is not mirror-symmetric. That case is asserted only against a left/right swap (errors of order 1 rad), < 0.05."""
    moving = np.array([human_pose(l_arm_dir=[0.2, 0.4 + 0.18 * math.sin(2 * math.pi * k / 60), -0.6],
                                  r_arm_dir=[0.0, -0.2, -0.9], torso_yaw_rad=0.09 * math.sin(2 * math.pi * k / 60),
                                  squat_depth_m=0.05 * (1 + 0.6 * math.sin(2 * math.pi * k / 60)),
                                  l_foot_offset_m=[0.06 * math.sin(2 * math.pi * k / 60), 0.0, 0.0])
                       for k in range(120)])
    err_j, err_r = _mirror_error(_variant(model, self_collision_enabled=False), moving)
    assert err_j < 1e-6 and err_r < 1e-6, (err_j, err_r)
    pose = human_pose(l_arm_dir=[0.3, 0.6, -0.5], l_forearm_dir=[0.9, 0.2, 0.3], r_arm_dir=[0.1, -0.2, -0.95],
                      r_forearm_dir=[0.7, 0.0, -0.7], torso_yaw_rad=0.2, l_foot_offset_m=[0.15, 0.03, 0.0])
    for points in (moving, np.repeat(pose[None], 75, axis=0)):
        err_j, err_r = _mirror_error(rt, points)
        assert err_j < 0.05 and err_r < 0.05, (err_j, err_r)


def _flip_palms(points, start):
    Q = points.copy()
    for s in ("left", "right"):
        Q[start:, [KP[f"{s}_index_mcp"], KP[f"{s}_pinky_mcp"]]] = points[start:, [KP[f"{s}_pinky_mcp"],
                                                                                   KP[f"{s}_index_mcp"]]]
    return Q


def _unobservable_left_palm(points, start, how):
    """Left palm orientation unknown from frame `start` on: MCPs missing (NaN) or collapsed onto one point at two
    different places (spread 0 < hand.min_mcp_spread_m -> body_frames reason mcp_spread_too_short)."""
    P = points.copy()
    if how == "missing":
        P[start:, [KP["left_index_mcp"], KP["left_pinky_mcp"]]] = np.nan
    else:
        mid = P[start:, KP["left_wrist"]] + np.asarray(how, dtype=np.float64)
        P[start:, KP["left_index_mcp"]] = mid
        P[start:, KP["left_pinky_mcp"]] = mid
    return P


def test_default_hands_are_position_only_and_wrists_hold_the_posture(rt):
    """configs/retarget_gmr.json rotation_weight_scale.hand = 0 (default since 2026-11-12, deviation from 重构方案
    §4.2.3): no hand rotation task, the wrist joints stay at posture_default_q (zero-width box), and the palm keypoints
    change nothing (measured: bit-identical references with flipped palms)."""
    P = still(70, t_pose=True)
    a = retarget_skeletons_gmr(sequence(P), rt)
    b = retarget_skeletons_gmr(sequence(_flip_palms(P, 45)), rt)
    assert np.array_equal(a["q36"], b["q36"])
    wr = [_j(n) for s in ("left", "right") for n in SPEC.groups[f"{s}_wrist"]]
    assert np.max(np.abs(a["q36"][:, wr] - rt.posture_q[[w - 7 for w in wr]])) < 1e-6    # QP tolerance: 2.3e-7
    assert not {"left_hand", "right_hand"} & set(a["diagnostics"][-1].rotation_bodies)


def test_unknown_hand_orientation_removes_the_rotation_task_only_for_that_hand(model):
    """6D-hand variant (rotation_weight_scale.hand = 1, GMR's and 重构方案 §4.2.3's setting; not the default)."""
    rt = _variant(model, rotation_weight_scale__hand=1.0)
    P = still(70, t_pose=True)
    lw = [_j(n) for n in SPEC.groups["left_wrist"]]
    rw = [_j(n) for n in SPEC.groups["right_wrist"]]
    a = retarget_skeletons_gmr(sequence(P), rt)
    b = retarget_skeletons_gmr(sequence(_flip_palms(P, 45)), rt)
    assert np.degrees(np.max(np.abs(a["q36"][-1][lw] - b["q36"][-1][lw]))) > 10.0    # a known palm drives the wrist
    assert {"left_hand", "right_hand"} <= set(a["diagnostics"][-1].rotation_bodies)
    runs = [retarget_skeletons_gmr(sequence(_unobservable_left_palm(P, 40, how)), rt)
            for how in ("missing", [0.0, 0.08, 0.0], [0.0, 0.07, 0.03])]
    for out in runs:
        diag = out["diagnostics"][-1]
        assert diag.status == "tracking" and "left_hand_orientation_unknown" in diag.held_groups
        assert diag.body_frames.poses["left_hand"].quat_wxyz is None
        assert "left_hand" not in diag.rotation_bodies and "right_hand" in diag.rotation_bodies
        costs = [v for k, v in diag.active_costs.items() if k.endswith(":left_wrist_yaw_link")]
        assert costs and all(pc > 0.0 and rc == (0.0, 0.0, 0.0) for pc, rc in costs)   # position only
    # Nothing is fabricated from the unobservable palm: how it is unobservable does not change a single bit.
    assert np.array_equal(runs[0]["q36"], runs[1]["q36"]) and np.array_equal(runs[0]["q36"], runs[2]["q36"])
    # The right palm still drives the right wrist. (A right-palm flip also moves the left wrist by 0.038 rad, measured
    # 2026-11-11, through the shared waist / arm chain of the whole-body IK: coupling, not a left-hand rotation task.)
    c = retarget_skeletons_gmr(sequence(_flip_palms(_unobservable_left_palm(P, 40, "missing"), 45)), rt)
    assert np.degrees(np.max(np.abs(runs[0]["q36"][-1][rw] - c["q36"][-1][rw]))) > 10.0


def test_rotation_weights_scale_with_orientation_quality_and_free_axis(rt, model):
    out = retarget_skeletons_gmr(sequence(still(40), reproj_px=6.0), rt)
    diag = out["diagnostics"][-1]
    ik = rt.ik
    for key, (_pc, rot) in diag.active_costs.items():
        stage, link = key.split(":")
        body, _pw, rw, _po, _ro = ik[f"ik_match_table{stage}"][link]
        if rw * rt.rot_weight_scale[body] == 0:                  # no rotation task (hands: position-only default)
            assert rot == (0.0, 0.0, 0.0), (key, rot)
            continue
        q = diag.body_frames.poses[body].orientation_quality
        assert 0.0 < q < 1.0
        assert rot[0] == pytest.approx(rw * q) and rot[2] == pytest.approx(rw * q)
        assert rot[1] == pytest.approx(rw * q * (rt.free_scale if body == "pelvis" else 1.0))
    half = _variant(model, free_axis_rotation_scale=0.5)
    retarget_skeletons_gmr(sequence(still(40)), half)
    pelvis = [v for k, v in half.last_diagnostics.active_costs.items() if k.endswith(":pelvis")]
    assert pelvis and all(rot[1] == pytest.approx(0.5 * rot[0]) for _pc, rot in pelvis)


def test_joint_limits_hold_for_extreme_poses(rt):
    frames = []
    for k in range(150):
        s = math.sin(2 * math.pi * k / 50)
        frames.append(human_pose(l_arm_dir=[0, 0.2, 1.0], r_arm_dir=[1.0, -s, 0.3], l_forearm_dir=[-1, 0, 0.5],
                                 squat_depth_m=0.2 * (1 + s), torso_pitch_rad=0.8 * s, torso_roll_rad=0.4,
                                 torso_yaw_rad=1.2 * s, l_foot_offset_m=[0.3 * s, 0.2, 0.0]))
    out = retarget_skeletons_gmr(sequence(np.array(list(still(30)) + frames)), rt)
    j = out["q36"][:, 7:]
    assert np.all(j >= SPEC.lower) and np.all(j <= SPEC.upper)
    assert np.all(np.isfinite(out["q36"])) and np.all(np.isfinite(out["dq35"]))
    assert np.sum((j <= SPEC.lower + 1e-6) | (j >= SPEC.upper - 1e-6)) > 0      # the poses do reach limits
    for r in out["references"]:
        r.validate()


def test_velocity_box_bounds_every_frame_step(model):
    """A low test limit (3 rad/s = 0.1 rad per 30 Hz frame) makes the per-frame box visible: after a one-frame arm
    teleport every IK solution step stays inside it and the joints catch up over several frames."""
    rt_ = _variant(model, velocity_limit__rad_s=3.0)
    rest, up = human_pose(), human_pose(l_arm_dir=[0.0, 1.0, 0.0], l_forearm_dir=[0.0, 1.0, 0.0])
    pts = np.array([rest] * 40 + [up] * 30)
    rt_.reset()
    q_ik, limited = [], []
    for sk in sequence(pts):
        rt_.step(sk)
        q_ik.append(rt_.core.q)                                   # the IK solution (the published one is blended)
        limited.append(rt_.last_diagnostics.velocity_limited_joints)
    steps = np.abs(np.diff(np.array(q_ik)[N_CAL:, 7:], axis=0))
    assert np.max(steps) <= 3.0 / FPS + 1e-6
    assert max(limited[40:]) > 0                                  # the box was active after the teleport
    final = retarget_skeletons_gmr(sequence(np.array([rest] * 40 + [up] * 60)), rt_)["q36"][-1]
    assert final[_j("left_shoulder_roll_joint")] > 1.0            # ... and the arm still arrives


def test_lost_skeleton_holds_and_missing_limb_freezes_its_joints(rt):
    pts = still(70)
    pts[45:52, KP["left_hip"]] = np.nan                           # trunk missing -> LOST
    out = retarget_skeletons_gmr(sequence(pts), rt)
    assert all(out["status"][45:52] == "no_valid_reference")
    for r in out["references"][45:52]:
        assert np.array_equal(r.to_q36(), out["references"][44].to_q36()) and np.all(r.to_dq35() == 0.0)
    assert out["status"][52] == "tracking"
    pts = np.array([human_pose(root_xy_m=[0.01 * max(0, k - 45), 0.0]) for k in range(70)])
    pts[50:, KP["left_elbow"]] = np.nan
    out = retarget_skeletons_gmr(sequence(pts), rt)
    la = [_j(n) for n in SPEC.groups["left_arm"] + SPEC.groups["left_wrist"]]
    assert "left_arm" in out["held"][60] and out["status"][60] == "tracking"
    assert np.max(np.abs(out["q36"][60][la] - out["q36"][49][la])) < 1e-9          # held, not extrapolated
    assert out["q36"][-1][0] > out["q36"][49][0] + 0.05                             # the root kept moving


def test_arm_gate_freezes_an_arm_with_implausible_bone_lengths(rt):
    """Shared arm observation gate (gmr_backend Method 6, configs/retarget_keypoint_ik.json arm_gate): a right forearm
    1.8x its calibrated length freezes the right arm (held, zero velocity) while the left arm keeps tracking; a plausible
    length releases it."""
    frames = [human_pose(l_arm_dir=[0.3 * math.sin(k / 6), 0.5, -0.8], r_arm_dir=[0.2 + 0.2 * math.sin(k / 7), -0.3, -0.9])
              for k in range(80)]
    P = np.array(frames)
    for k in range(50, 60):
        P[k, KP["right_wrist"]] = P[k, KP["right_elbow"]] + 1.8 * (P[k, KP["right_wrist"]] - P[k, KP["right_elbow"]])
    out = retarget_skeletons_gmr(sequence(P), rt)
    ra = [_j(n) for n in SPEC.groups["right_arm"] + SPEC.groups["right_wrist"]]
    la = [_j(n) for n in SPEC.groups["left_arm"]]
    for k in range(50, 60):
        assert out["status"][k] == "tracking"
        assert {"right_arm", "right_arm_quality_arm_freeze"} <= set(out["held"][k])
        assert out["diagnostics"][k].arm_rejected == ("right",)
        assert np.max(np.abs(out["q36"][k][ra] - out["q36"][49][ra])) < 1e-9          # held, not extrapolated
    assert np.max(np.abs(out["q36"][59][la] - out["q36"][49][la])) > 0.05            # the left arm kept tracking
    assert "right_arm_quality_arm_freeze" not in out["held"][60] and out["diagnostics"][60].arm_rejected == ()


def _forearm(arm, bend, toward):
    a = np.asarray(arm, dtype=np.float64) / np.linalg.norm(arm)
    t = np.asarray(toward, dtype=np.float64) - np.dot(toward, a) * a
    return math.cos(bend) * a + math.sin(bend) * t / np.linalg.norm(t)


def _elbow_case(retargeter, arm, plan):
    """Right arm along `arm`, forearm bent by `bend` towards `toward` per frame. Returns (frames past straight, bend error
    p95 on tracked post-blend frames (rad), max |shoulder yaw|); robot bend = straight - q_elbow (G1 chain, FK)."""
    P = np.array([human_pose(r_arm_dir=arm, r_forearm_dir=_forearm(arm, b, tw)) for b, tw in plan])
    u = lambda v: v / np.linalg.norm(v)                                                   # noqa: E731
    bend = np.array([math.acos(np.clip(np.dot(u(p[KP["right_elbow"]] - p[KP["right_shoulder"]]),
                                              u(p[KP["right_wrist"]] - p[KP["right_elbow"]])), -1.0, 1.0)) for p in P])
    out = retarget_skeletons_gmr(sequence(P), retargeter)
    e = out["q36"][:, _j("right_elbow_joint")]
    straight = retargeter.elbow_straight_rad.get("right", STRAIGHT_RAD) if retargeter.elbow_straight_rad else STRAIGHT_RAD
    ok = (out["status"] == "tracking") & np.array(["blend" not in h for h in out["held"]])
    err = np.abs((straight - e) - bend)[ok]
    return int(np.sum(e > straight + 1e-4)), float(np.percentile(err, 95)), \
        float(np.max(np.abs(out["q36"][:, _j("right_shoulder_yaw_joint")])))


STRAIGHT_RAD = 1.5164          # elbow_straight_angle() of the G1 MJCF, measured 2026-11-12


def test_elbow_straight_angle_comes_from_forward_kinematics(rt, model):
    for s in ("left", "right"):
        e = rt.elbow_straight_rad[s]
        assert e == pytest.approx(STRAIGHT_RAD, abs=1e-3)
        q = np.zeros(model.nq)
        q[3], q[_j(f"{s}_elbow_joint")] = 1.0, e
        d = _fk(model, q)
        fore = d.xpos[model.body(f"{s}_wrist_yaw_link").id] - d.xpos[model.body(f"{s}_elbow_link").id]
        assert fore[2] / np.linalg.norm(fore) < -0.9999                # in line with the (vertical) virtual upper arm
    assert np.allclose(rt.elbow_limit.hi, [rt.elbow_straight_rad[s] for s in ("left", "right")])
    off = _variant(model, elbow_max_hyperextension_rad=None, elbow_angle_cost=0.0)
    assert off.elbow_limit is None and off.elbow_task is None
    for bad in ({"elbow_max_hyperextension_rad": -0.1}, {"elbow_angle_cost": -1.0}):
        with pytest.raises(ValueError):
            _variant(model, **bad)


def test_fast_straightening_does_not_flip_the_elbow(rt, model):
    """gmr_backend Method 8. Abducted right arm, forearm flexed upwards, straightened within three frames, re-flexed
    forwards (the MAMMA failure pattern, frames 113-116 of mamma_3a_gmr_v3). Measured 2026-11-12 (frames past straight
    / bend error p95 / max |shoulder yaw|): default 0 / 0.026 rad / 1.50 rad; without bound and angle task 32 / 1.88 rad
    (hyperextension alias); bound only 0 / 1.30 rad (stuck straight); keypoint_ik 0 / 0.097 rad on this case (it aliases
    on others: 35 frames on a repeated bend sweep, scratch probe 2026-11-12). Plausible poses only: the yaw stays within
    a human shoulder's rotation range."""
    up, fwd = [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]
    plan = [(1.3, up)] * 40 + [(0.8, up), (0.3, up), (0.03, up)] + [(0.03, up)] * 4 + [(0.6, fwd), (1.3, fwd)] + \
        [(1.3, fwd)] * 30
    arm = [0.0, -1.0, 0.0]
    past, err, yaw = _elbow_case(rt, arm, plan)
    assert past == 0 and err < 0.1 and yaw < 2.0, (past, err, yaw)
    past, err, _ = _elbow_case(_variant(model, elbow_max_hyperextension_rad=None, elbow_angle_cost=0.0), arm, plan)
    assert past > 0 and err > 0.5, (past, err)                    # the defect both measures address
    past, err, _ = _elbow_case(_variant(model, elbow_angle_cost=0.0), arm, plan)
    assert past == 0 and err > 0.5, (past, err)                   # the bound alone: a straight arm instead


def _nv(**few):
    nv = np.full(27, 3, dtype=np.int64)
    for name, n in few.items():
        nv[KP[name]] = n
    return nv


def _seq_views(points, views):
    return [skeleton(p, (k + 1) / FPS, seq=k, n_views=v) for k, (p, v) in enumerate(zip(points, views))]


def test_two_view_points_hold_their_limb_and_a_two_view_trunk_holds_the_body(rt, model):
    """min_views_for_new_motion = 3 (2026-11-12, MPI-INF-3DHP ground truth: 2-view points > 10 cm off in 15 % of cases).
    A 2-view left wrist holds the left arm while the right arm follows; a 2-view hip holds the whole body."""
    frames = [human_pose(l_arm_dir=[0.3 * math.sin(k / 6), 0.5, -0.8], r_arm_dir=[0.3 * math.sin(k / 6), -0.5, -0.8])
              for k in range(90)]
    views = [_nv(left_wrist=2) if 50 <= k < 60 else _nv() for k in range(90)]
    out = retarget_skeletons_gmr(_seq_views(frames, views), rt)
    la = [_j(n) for n in SPEC.groups["left_arm"]]
    ra = [_j(n) for n in SPEC.groups["right_arm"]]
    for k in range(50, 60):
        assert out["status"][k] == "tracking" and "left_arm" in out["held"][k]
        assert np.max(np.abs(out["q36"][k][la] - out["q36"][49][la])) < 1e-9
    assert np.max(np.abs(out["q36"][59][ra] - out["q36"][49][ra])) > 0.05
    views = [_nv(right_hip=2) if 50 <= k < 55 else _nv() for k in range(90)]
    out = retarget_skeletons_gmr(_seq_views(frames, views), rt)
    assert all(out["status"][50:55] == "no_valid_reference") and out["status"][55] == "tracking"


def test_a_briefly_unobserved_trunk_point_holds_the_trunk_and_its_limb_only(model):
    """gmr_backend Method 9c (trunk_hold_max_s 0.5 here; OFF in configs/retarget_gmr.json: see its trunk_hold_note). The right hip has two views for 5 frames while the operator walks forward and swings both
    arms: status stays tracking, root and waist stay, the right leg (attached to that hip) is held, the arms keep
    moving; on release the root reaches the IK solution through the release blend (no jump). Longer than
    trunk_hold_max_s (0.5 s): the whole body is held as before."""
    frames = [human_pose(l_arm_dir=[0.3 * math.sin(k / 6), 0.5, -0.8], r_arm_dir=[0.3 * math.sin(k / 6), -0.5, -0.8],
                         root_xy_m=[0.01 * max(0, k - 40), 0.0]) for k in range(100)]
    views = [_nv(right_hip=2) if 50 <= k < 55 else _nv() for k in range(100)]
    rt = _variant(model, trunk_hold_max_s=0.5)
    out = retarget_skeletons_gmr(_seq_views(frames, views), rt)
    q = out["q36"]
    waist = [_j(n) for n in SPEC.joint_names if n.startswith("waist_")]
    rl = [_j(n) for n in SPEC.groups["right_leg"]]
    la = [_j(n) for n in SPEC.groups["left_arm"]]
    for k in range(50, 55):
        assert out["status"][k] == "tracking" and {"trunk_hold", "right_leg"} <= set(out["held"][k])
        assert out["diagnostics"][k].trunk_hold
        assert np.max(np.abs(q[k][rl] - q[49][rl])) < 1e-4                 # held (QP tolerance, 1e-5 over 5 frames)
    assert np.max(np.abs(q[54][:3] - q[49][:3])) < 0.004 and np.max(np.abs(q[54][waist] - q[49][waist])) < 0.01
    assert np.max(np.abs(q[54][la] - q[49][la])) > 0.02                   # the arms kept following
    step_x = np.abs(np.diff(q[49:75, 0]))
    assert np.max(step_x) < 0.01 * 0.7955 * 2.5                          # root x: no catch-up jump (walk 0.008 m / frame)
    assert q[80, 0] > q[49, 0] + 0.15 and "trunk_hold" not in out["held"][55]
    views = [_nv(right_hip=2) if 50 <= k < 80 else _nv() for k in range(100)]
    out = retarget_skeletons_gmr(_seq_views(frames, views), rt)
    st = list(out["status"][50:80])
    assert st[:15] == ["tracking"] * 15 and st[17:] == ["no_valid_reference"] * 13       # 0.5 s at 30 Hz


def test_release_blend_reaches_the_ik_solution_without_a_jump(rt, model):
    """gmr_backend Method 9b. The left arm is held for 0.5 s (2-view wrist) while the operator raises it; on release the
    published shoulder roll moves to the IK value through a 0.3 s linear blend instead of jumping (without the blend:
    one step of the full difference)."""
    rest, up = human_pose(), human_pose(l_arm_dir=[0.0, 1.0, 0.0], l_forearm_dir=[0.0, 1.0, 0.0])
    frames = [rest] * 45 + [up] * 60
    views = [_nv(left_wrist=2) if 45 <= k < 60 else _nv() for k in range(105)]
    j = _j("left_shoulder_roll_joint")
    a = retarget_skeletons_gmr(_seq_views(frames, views), rt)["q36"][:, j]
    b = retarget_skeletons_gmr(_seq_views(frames, views), _variant(model, release_blend_s=0.0))["q36"][:, j]
    jump = float(np.max(np.abs(np.diff(b[58:70]))))
    step = float(np.max(np.abs(np.diff(a[58:70]))))
    assert jump > 0.8                                             # the held arm catches up in one frame without it
    assert step < jump / 6.0                                      # 0.3 s at 30 Hz = 9 frames of blend
    assert abs(a[75] - b[75]) < 1e-6 and a[75] > 1.0              # blend finished: same pose, arm raised


def test_swivel_hold_keeps_the_shoulder_yaw_while_the_arm_is_straight(rt, model):
    """gmr_backend Method 9a. A straight arm swinging forward / sideways with keypoint noise in the (unobservable)
    swivel: the shoulder yaw stays at its value from when the arm straightened; re-bending releases it."""
    rng = np.random.default_rng(5)
    frames = []
    for k in range(120):
        arm = [0.6 + 0.2 * math.sin(k / 10), -0.6, -0.5]
        if k < 40 or k >= 100:
            fore = [0.0, 0.0, 1.0]                                # bent upwards: swivel observable
            frames.append(human_pose(r_arm_dir=arm, r_forearm_dir=_forearm(arm, 1.2, fore)))
        else:                                                     # straight, a few degrees of noise in any direction
            noise = rng.normal(0.0, 0.04, 3)
            frames.append(human_pose(r_arm_dir=arm, r_forearm_dir=np.asarray(arm) / np.linalg.norm(arm) + noise))
    out = retarget_skeletons_gmr(sequence(np.array(frames)), rt)
    yaw = out["q36"][:, _j("right_shoulder_yaw_joint")]
    held = [any(h == "right_swivel_hold" for h in hs) for hs in out["held"]]
    assert all(held[45:98]) and not any(held[105:])
    assert float(np.ptp(yaw[45:98])) < 1e-6                       # held: no motion from the unobservable swivel
    free = retarget_skeletons_gmr(sequence(np.array(frames)), _variant(model, swivel_hold={"enabled": False}))
    assert float(np.ptp(free["q36"][45:98, _j("right_shoulder_yaw_joint")])) > 0.05


def test_deterministic_causal_and_velocity_is_a_backward_difference(rt, model):
    frames = np.array([human_pose(l_arm_dir=[0.3 * math.sin(k / 9), 0.4, -0.8], squat_depth_m=0.1 * abs(math.sin(k / 15)),
                                  torso_yaw_rad=0.3 * math.sin(k / 20), root_xy_m=[0.01 * k, 0.0])
                       for k in range(90)])
    a = retarget_skeletons_gmr(sequence(frames), rt)
    b = retarget_skeletons_gmr(sequence(frames), rt)
    c = retarget_skeletons_gmr(sequence(frames), GmrRetargeter(model=model))
    prefix = retarget_skeletons_gmr(sequence(frames[:60]), rt)
    assert np.array_equal(a["q36"], b["q36"]) and np.array_equal(a["dq35"], b["dq35"])
    assert np.array_equal(a["q36"], c["q36"]) and np.array_equal(a["q36"][:60], prefix["q36"])
    q, dq, k = a["q36"], a["dq35"], 70
    dt = 1.0 / FPS
    alpha = dt / (rt._vel_ema_tau_s + dt)
    raw_lin = (q[k, :3] - q[k - 1, :3]) * FPS
    raw_jnt = (q[k, 7:] - q[k - 1, 7:]) * FPS
    assert np.allclose(dq[k, :3], dq[k - 1, :3] + alpha * (raw_lin - dq[k - 1, :3]), atol=1e-9)
    assert np.allclose(dq[k, 6:], dq[k - 1, 6:] + alpha * (raw_jnt - dq[k - 1, 6:]), atol=1e-9)

    raw_rt = _variant(model, velocity_filter={"mode": "off"})
    u = retarget_skeletons_gmr(sequence(frames), raw_rt)
    assert np.allclose(u["dq35"][k, :3], (u["q36"][k, :3] - u["q36"][k - 1, :3]) * FPS, atol=1e-9)
    assert np.allclose(u["dq35"][k, 6:], (u["q36"][k, 7:] - u["q36"][k - 1, 7:]) * FPS, atol=1e-9)


def test_root_relative_scaling_variant(model):
    """GMR's own scale_human_data with calibrated factors (scaling 'root_relative'): valid references, the left-arm
    raise still lands on the left arm. Feet-on-floor is NOT asserted for this mode (the scaled ankle height differs
    from the robot's); its measured sole height is reported by tools/retarget_ab.py."""
    rr = _variant(model, scaling="root_relative")
    frames = list(still(40)) + [human_pose(l_arm_dir=[0.0, 1.0, 0.0], l_forearm_dir=[0.0, 1.0, 0.0])] * 40
    out = retarget_skeletons_gmr(sequence(np.array(frames)), rr)
    for r in out["references"]:
        r.validate()
    assert set(out["status"][N_CAL:]) == {"tracking"}
    assert out["q36"][-1][_j("left_shoulder_roll_joint")] > 1.0
    assert abs(out["q36"][-1][_j("right_shoulder_roll_joint")] - out["q36"][39][_j("right_shoulder_roll_joint")]) < 0.05
    info = rr.last_diagnostics.scale
    assert info["s_leg"] == pytest.approx(rr.scale) and info["s_upper"] > 0.0


def test_unknown_foot_orientation_holds_heading_aligned_sole_without_fabricating_body_frame(rt, model):
    """gmr_backend Method 9d (foot_orientation_hold). When toes drop below 3 views, BodyFrames keeps quat_wxyz = None
    and held_groups records '<side>_foot_orientation_unknown', while the IK foot rotation target holds the last
    observed orientation in the horizontal pelvis-yaw frame and decays smoothly to flat heading-aligned I_3."""
    frames = [human_pose(l_foot_offset_m=[0.0, 0.0, 0.0]) for _ in range(80)]
    views = [_nv(left_big_toe=2, left_small_toe=2) if k >= 40 else _nv() for k in range(80)]
    out = retarget_skeletons_gmr(_seq_views(frames, views), rt)
    diag = out["diagnostics"][-1]
    q = out["q36"][-1]
    assert diag.status == "tracking"
    assert diag.body_frames.poses["left_foot"].quat_wxyz is None
    assert "left_foot_orientation_unknown" in diag.held_groups
    assert "left_foot" in diag.rotation_bodies
    assert abs(q[_j("left_ankle_pitch_joint")] - q[_j("right_ankle_pitch_joint")]) < 0.05
    assert abs(q[_j("left_hip_yaw_joint")]) < 0.05
    assert np.max(np.abs(_sole_z(rt, q)["left"])) < 0.01
    off = _variant(model, foot_orientation_hold__enabled=False)
    out_off = retarget_skeletons_gmr(_seq_views(frames, views), off)
    assert "left_foot" not in out_off["diagnostics"][-1].rotation_bodies


def test_knee_min_bound_prevents_backward_hyperextension(rt, model):
    """gmr_backend Method 8c (knee_min_rad = 0.0 default)."""
    assert np.allclose(rt.knee_limit.lo, [0.0, 0.0])
    assert _variant(model, knee_min_rad=None).knee_limit is None
    rt_min = _variant(model, leg_reach_scale=1.0, knee_min_rad=0.08)
    out = retarget_skeletons_gmr(sequence(still(60)), rt_min)
    knees = out["q36"][N_CAL:, [_j("left_knee_joint"), _j("right_knee_joint")]]
    assert np.min(knees) >= 0.08 - 1e-4


def test_two_view_bridge_gates_consistent_segments_after_calibration_only(model):
    """gmr_backend Method 9e (two_view_bridge, OFF by default). Never calibrates on 2-view trunk/legs; post-calibration,
    bridges a consistent 2-view wrist anchored by a 3-view elbow within max_bridge_s, and rejects stretched bones,
    high reprojection error, or expired bridges."""
    rt_b = _variant(model, two_view_bridge__enabled=True)
    # 1. Never calibrates when hip has only 2 views
    cal_views = [_nv(left_hip=2) for _ in range(40)]
    out_cal = retarget_skeletons_gmr(_seq_views(still(40), cal_views), rt_b)
    assert all(s == "calibrating" for s in out_cal["status"])
    # 2. Consistent 2-view wrist post-calibration is bridged for <= max_bridge_s (0.5 s = 15 frames at 30 Hz)
    frames = [human_pose(l_arm_dir=[0.25 * math.sin(k / 8), 0.5, -0.8]) for k in range(95)]
    views = [_nv(left_wrist=2) if 45 <= k < 70 else _nv() for k in range(95)]
    out = retarget_skeletons_gmr(_seq_views(frames, views), rt_b)
    assert "left_wrist" in out["diagnostics"][50].two_view_bridged
    assert "left_arm" not in out["held"][50]
    assert "left_arm" in out["held"][68]                          # > 0.5 s without 3-view re-observation -> held again
    # 3. Stretched 2-view bone or high reproj_px is rejected immediately
    bad_frames = np.array(frames)
    bad_frames[46, KP["left_wrist"]] = bad_frames[46, KP["left_elbow"]] + 1.3 * (
        bad_frames[46, KP["left_wrist"]] - bad_frames[46, KP["left_elbow"]])
    out_bad = retarget_skeletons_gmr(_seq_views(bad_frames, views), rt_b)
    assert "left_wrist" not in out_bad["diagnostics"][46].two_view_bridged and "left_arm" in out_bad["held"][46]
    high_rp = [skeleton(frames[k], (k + 1) / FPS, seq=k, n_views=views[k], reproj_px=8.0 if k == 46 else 1.5)
               for k in range(95)]
    out_rp = retarget_skeletons_gmr(high_rp, rt_b)
    assert "left_wrist" not in out_rp["diagnostics"][46].two_view_bridged and "left_arm" in out_rp["held"][46]


def test_foot_orientation_so3_smooth_recovery_and_debounce(model):
    """Tier-1 (Method 9d symmetric recovery): after toes drop below 3 views and foot orientation decays to I_3,
    a 1-frame edge flicker is debounced and a sustained 35 deg re-acquisition ramps smoothly instead of jumping."""
    # Rotate left toes yaw +35 deg around left ankle to create a large orientation discontinuity upon re-acquisition
    def _pose_with_lfoot_yaw(yaw_deg: float):
        p = human_pose()
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        ank = p[KP["left_ankle"]].copy()
        for name in ("left_heel", "left_big_toe", "left_small_toe"):
            p[KP[name]] = ank + Rz @ (p[KP[name]] - ank)
        return p

    # 0..39 cal, 40..69 toes missing (decays to I_3), 70 1-frame flicker (debounced), 71 missing, 72..99 toes back at 35 deg
    frames = [_pose_with_lfoot_yaw(35.0 if k >= 70 else 0.0) for k in range(100)]
    views = []
    for k in range(100):
        if 40 <= k < 70 or k == 71:
            views.append(_nv(left_big_toe=2, left_small_toe=2))
        else:
            views.append(_nv())
    seq = _seq_views(frames, views)

    rt_smooth = _variant(model, foot_orientation_hold__min_recover_frames=2, foot_orientation_hold__recover_max_rad_s=3.5)
    rt_snap = _variant(model, foot_orientation_hold__min_recover_frames=1, foot_orientation_hold__recover_max_rad_s=0.0,
                       velocity_limit__human_enabled=False)
    out_s = retarget_skeletons_gmr(seq, rt_smooth)
    out_raw = retarget_skeletons_gmr(seq, rt_snap)

    j_hy = _j("left_hip_yaw_joint")
    # Frame 70 is a 1-frame flicker -> debounced (stays near 0, flagged as recovering)
    assert "left_foot" in out_s["diagnostics"][70].foot_recovering
    assert abs(out_s["q36"][70, j_hy] - out_s["q36"][69, j_hy]) < 0.05
    # Across the flicker + recovery window (frames 69..85), smooth single-frame step is much smaller than snap recovery
    max_step_s = float(np.max(np.abs(np.diff(out_s["q36"][69:85, j_hy]))))
    max_step_raw = float(np.max(np.abs(np.diff(out_raw["q36"][69:85, j_hy]))))
    assert max_step_s < max_step_raw * 0.5
    # Eventually converges to the real 35 deg foot orientation
    assert abs(out_s["q36"][-1, j_hy] - out_raw["q36"][-1, j_hy]) < 0.05


def test_human_velocity_limit_caps_single_frame_step(model):
    """Tier-1: human_rad_s tightens the per-frame velocity box while preserving URDF hardware limits as fallback."""
    rt_h = GmrRetargeter(model=model)
    rt_hw = _variant(model, velocity_limit__human_enabled=False)
    assert rt_h.v_max is not None and rt_h.v_max_hw is not None
    assert np.all(rt_h.v_max <= rt_h.v_max_hw + 1e-12)
    assert np.any(rt_h.v_max < rt_h.v_max_hw - 1.0)
    assert np.allclose(rt_hw.v_max, rt_hw.v_max_hw)


def test_leg_occlusion_relax_lowers_raised_leg_and_escalates_timeout(model):
    """Tier-1 (Method 9f): a single occluded raised leg holds for <= grace_s, softly relaxes toward stance inside the
    QP between grace_s and timeout_s, and escalates to no_valid_reference ('right_leg_hold_timeout') past timeout_s."""
    # Raise right leg after calibration (frames 40..54), then occlude right leg for 65 frames (~2.17 s at 30 Hz)
    def _raised_right_leg():
        p = human_pose()
        hip = p[KP["right_hip"]].copy()
        # Bend right knee forward/up significantly (~55 deg flexion)
        p[KP["right_knee"]] = hip + np.array([0.28, 0.0, -0.32])
        p[KP["right_ankle"]] = p[KP["right_knee"]] + np.array([-0.05, 0.0, -0.40])
        for n in ("right_heel", "right_big_toe", "right_small_toe"):
            p[KP[n]] = p[KP["right_ankle"]] + np.array([0.05 if "toe" in n else -0.05, 0.0, -0.06])
        return p

    frames = list(still(40)) + [_raised_right_leg() for _ in range(85)]
    views = [_nv(right_knee=0, right_ankle=0, right_heel=0, right_big_toe=0, right_small_toe=0)
             if k >= 55 else _nv() for k in range(125)]
    seq = _seq_views(frames, views)

    rt_rel = _variant(model, leg_occlusion_relax__enabled=True, leg_occlusion_relax__grace_s=0.15,
                      leg_occlusion_relax__relax_ramp_s=0.30, leg_occlusion_relax__timeout_s=1.2)
    rt_frz = _variant(model, leg_occlusion_relax__enabled=False)
    out_r = retarget_skeletons_gmr(seq, rt_rel)
    out_f = retarget_skeletons_gmr(seq, rt_frz)

    j_rk = _j("right_knee_joint")
    # 1. Within grace_s (frame 56, dt ~ 0.033 s): stays held like limb_freeze
    assert out_r["status"][56] == "tracking" and not out_r["diagnostics"][56].leg_relaxed
    assert abs(out_r["q36"][56, j_rk] - out_r["q36"][54, j_rk]) < 1e-3
    # 2. Between grace_s and timeout_s (frame 85, dt = 1.0 s): softly relaxes toward stance knee, unlike frozen baseline
    stance_rk = float(rt_rel.posture_q[SPEC.index("right_knee_joint")])
    assert "right_leg" in out_r["diagnostics"][85].leg_relaxed
    assert abs(out_r["q36"][85, j_rk] - stance_rk) < abs(out_f["q36"][85, j_rk] - stance_rk) - 0.15
    # 3. Past timeout_s (frame 100, dt = 1.5 s > 1.2 s): escalates to no_valid_reference
    assert out_r["status"][100] == "no_valid_reference"
    assert "right_leg_hold_timeout" in out_r["diagnostics"][100].reasons


def test_bad_inputs_raise(rt, model):
    rt.reset()
    rt.step(skeleton(human_pose(), 0.0))
    with pytest.raises(ValueError):
        rt.step(skeleton(human_pose(), 0.0))
    bad = skeleton(human_pose(), 1.0)
    bad.points_m = np.zeros((26, 3))
    with pytest.raises(ValueError):
        rt.step(bad)
    for change in ({"scaling": "bogus"}, {"root_height": "bogus"}, {"free_axis_rotation_scale": 2.0},
                   {"velocity_limit__rad_s": -1.0}, {"velocity_limit__human_rad_s": -1.0},
                   {"rotation_weight_scale__elbow": 1.0}, {"posture_cost": -1.0},
                   {"leg_reach_scale": 0.0}, {"leg_reach_scale": 1.05}, {"knee_min_rad": -0.5}, {"knee_min_rad": 4.0},
                   {"foot_orientation_hold__decay_tau_s": -0.1}, {"foot_orientation_hold__quality": 1.5},
                   {"foot_orientation_hold__min_recover_frames": 0}, {"foot_orientation_hold__recover_max_rad_s": -1.0},
                   {"leg_occlusion_relax__grace_s": -0.1}, {"leg_occlusion_relax__max_rad_s": 0.0},
                   {"leg_occlusion_relax__timeout_s": 0.05},
                   {"two_view_bridge__max_reproj_px": 0.0}, {"two_view_bridge__length_tol_ratio": 1.0},
                   {"shared_overrides": {"arm_gate": {"mode": "bogus"}}}):
        with pytest.raises(ValueError):
            _variant(model, **change)
