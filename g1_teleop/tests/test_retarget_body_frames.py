"""Gram-Schmidt body frames (retargeting/body_frames.py): documented axes, mirror equivariance, degeneracy -> None,
pelvis free axis + assumption, quality formula. numpy / scipy only (vision and robot runtimes)."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.config import load_config
from g1_teleop.contracts.conventions import matrix_from_quat_wxyz, quat_angle_rad, quat_wxyz_from_matrix
from g1_teleop.contracts.keypoints import KP, mirror_points_y
from g1_teleop.contracts.messages import BODY_FRAMES_6D, BODY_POINTS_3D
from g1_teleop.retargeting.body_frames import GramSchmidtBodyFrames, point_quality, rotation_matrix

from .test_retarget_synthetic_pose import human_pose, skeleton

EYE = np.eye(3)


@pytest.fixture(scope="module")
def bf():
    return GramSchmidtBodyFrames()


def _R(frames, name):
    return rotation_matrix(frames.poses[name])


def test_anatomical_pose_gives_the_documented_axes(bf):
    """Contract BodyPose docstring: pelvis / torso / feet = world axes when standing facing +X; hands in the
    anatomical pose (arms down, palms forward): X = -Z_W, Y = +Y_W, Z = +X_W."""
    frames = bf.build(skeleton(human_pose(palm_forward=True)))
    frames.validate()
    for name in ("pelvis", "torso", "left_foot", "right_foot"):
        assert np.allclose(_R(frames, name), EYE, atol=1e-9), name
    hand = np.column_stack([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    for name in ("left_hand", "right_hand"):
        assert np.allclose(_R(frames, name), hand, atol=1e-9), name
    p = human_pose(palm_forward=True)
    assert np.allclose(frames.poses["pelvis"].position_m, 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]]))
    assert np.allclose(frames.poses["torso"].position_m, 0.5 * (p[KP["left_shoulder"]] + p[KP["right_shoulder"]]))
    assert np.allclose(frames.poses["left_foot"].position_m, p[KP["left_ankle"]])
    assert np.allclose(frames.poses["right_hand"].position_m, p[KP["right_wrist"]])
    for name in BODY_POINTS_3D:
        assert frames.poses[name].quat_wxyz is None and frames.poses[name].orientation_quality == 0.0
    for name in BODY_FRAMES_6D:
        assert math.isclose(np.linalg.norm(frames.poses[name].quat_wxyz), 1.0, abs_tol=1e-12)


def test_heading_follows_the_body_and_frames_are_rotations(bf):
    frames = bf.build(skeleton(human_pose(torso_yaw_rad=0.7, root_xy_m=[0.4, -0.2])))
    frames.validate()
    want = Rotation.from_euler("z", 0.7).as_matrix()
    for name in ("pelvis", "torso", "left_foot", "right_foot"):
        R = _R(frames, name)
        assert np.allclose(R.T @ R, EYE, atol=1e-12) and math.isclose(np.linalg.det(R), 1.0, abs_tol=1e-12)
        assert np.allclose(R, want, atol=1e-9), name


def test_mirrored_skeleton_gives_mirrored_frames(bf):
    """Mirror through the XZ plane + left/right swap: R' = M R M with M = diag(1, -1, 1), i.e. q = (w, x, y, z) ->
    (w, -x, y, -z); positions (x, y, z) -> (x, -y, z); qualities unchanged."""
    p = human_pose(torso_yaw_rad=0.3, torso_pitch_rad=0.25, torso_roll_rad=0.1, l_arm_dir=[0.4, 0.5, -0.6],
                   r_forearm_dir=[0.6, -0.3, 0.2], l_foot_offset_m=[0.2, 0.05, 0.0])
    a = bf.build(skeleton(p))
    b = bf.build(skeleton(mirror_points_y(p)))
    M = np.diag([1.0, -1.0, 1.0])
    for name in BODY_FRAMES_6D + BODY_POINTS_3D:
        other = name.replace("left_", "TMP_").replace("right_", "left_").replace("TMP_", "right_")
        pa, pb = a.poses[name], b.poses[other]
        assert np.allclose(pb.position_m, M @ pa.position_m, atol=1e-12), name
        assert math.isclose(pa.position_quality, pb.position_quality, abs_tol=1e-12)
        if name in BODY_POINTS_3D:
            continue
        want = quat_wxyz_from_matrix(M @ matrix_from_quat_wxyz(pa.quat_wxyz) @ M)
        assert quat_angle_rad(want, pb.quat_wxyz) < 1e-9, name
        assert np.allclose(np.abs(want), np.abs(np.asarray(pa.quat_wxyz) * [1, -1, 1, -1]), atol=1e-9)
        assert math.isclose(pa.orientation_quality, pb.orientation_quality, abs_tol=1e-9)


def test_pelvis_free_axis_and_pitch_share_assumption():
    cfg = load_config("body_frames")
    theta = 0.4                                                  # forward trunk lean (sagittal), rad
    p = human_pose(torso_pitch_rad=theta)
    for share in (0.0, 0.5, 0.8, 1.0):
        c = copy.deepcopy(cfg)
        c["pelvis"]["trunk_share"] = share
        frames = GramSchmidtBodyFrames(c).build(skeleton(p))
        pose = frames.poses["pelvis"]
        assert pose.free_axis == "y" and f"{share:g} x trunk pitch" in pose.assumption
        R = rotation_matrix(pose)
        assert np.allclose(R[:, 1], [0.0, 1.0, 0.0], atol=1e-12)          # the measured hip line is exact
        pitch = math.atan2(R[0, 2], R[2, 2])                              # rotation of +Z towards +X about +Y
        assert math.isclose(pitch, share * theta, abs_tol=1e-9), share
    torso = GramSchmidtBodyFrames(cfg).build(skeleton(p)).poses["torso"]
    assert torso.free_axis is None and torso.assumption is None
    # legacy S45c order equals the Y-primary frame at share 0.5 for a sagittal lean with level hips
    c = copy.deepcopy(cfg)
    c["pelvis"]["primary_axis"] = "z"
    legacy = rotation_matrix(GramSchmidtBodyFrames(c).build(skeleton(p)).poses["pelvis"])
    assert np.allclose(legacy, rotation_matrix(GramSchmidtBodyFrames(cfg).build(skeleton(p)).poses["pelvis"]),
                       atol=1e-9)


def test_y_primary_keeps_the_hip_line_while_legacy_tilts_it():
    """Level hips + sideways trunk lean: the hip line is measured level; only the legacy order rolls the pelvis."""
    cfg = load_config("body_frames")
    p = human_pose(torso_roll_rad=0.3)
    R_y = rotation_matrix(GramSchmidtBodyFrames(cfg).build(skeleton(p)).poses["pelvis"])
    c = copy.deepcopy(cfg)
    c["pelvis"]["primary_axis"] = "z"
    R_z = rotation_matrix(GramSchmidtBodyFrames(c).build(skeleton(p)).poses["pelvis"])
    assert abs(R_y[2, 1]) < 1e-12                       # pelvis +Y horizontal (hips level)
    assert abs(R_z[2, 1]) > 0.1                         # legacy: hip line orthogonalised against the blended axis


@pytest.mark.parametrize("case, frame, reason", [
    ("left_hand_missing_index", "left_hand", "missing_points"),
    ("left_hand_collinear", "left_hand", "mcp_spread_too_short"),
    ("right_foot_toes_on_axis", "right_foot", "toe_line_near_foot_axis"),
    ("left_foot_toes_swapped", "left_foot", "sole_normal_below_limit"),
    ("hips_coincide", "pelvis", "hip_width_too_short"),
    ("trunk_collapsed", "torso", "trunk_too_short"),
    ("shoulder_line_along_spine", "torso", "shoulder_line_near_trunk_axis"),
])
def test_degenerate_geometry_gives_none(bf, case, frame, reason):
    p = human_pose()
    if case == "left_hand_missing_index":
        p[KP["left_index_mcp"]] = np.nan
    elif case == "left_hand_collinear":
        p[KP["left_index_mcp"]] = p[KP["left_pinky_mcp"]]
    elif case == "right_foot_toes_on_axis":
        heel = p[KP["right_heel"]]
        d = p[KP["right_big_toe"]] - heel
        p[KP["right_big_toe"]] = heel + d
        p[KP["right_small_toe"]] = heel + 1.3 * d                 # toes on the heel -> toe line
    elif case == "left_foot_toes_swapped":
        b, s = p[KP["left_big_toe"]].copy(), p[KP["left_small_toe"]].copy()
        p[KP["left_big_toe"]], p[KP["left_small_toe"]] = s, b
    elif case == "hips_coincide":
        mid = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
        p[KP["left_hip"]] = mid + [0.0, 0.01, 0.0]
        p[KP["right_hip"]] = mid - [0.0, 0.01, 0.0]
    elif case == "trunk_collapsed":
        mid = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
        p[KP["left_shoulder"]] = mid + [0.0, 0.18, 0.05]
        p[KP["right_shoulder"]] = mid + [0.0, -0.18, 0.05]
    elif case == "shoulder_line_along_spine":
        mid = 0.5 * (p[KP["left_shoulder"]] + p[KP["right_shoulder"]])
        p[KP["left_shoulder"]] = mid + [0.0, 0.02, 0.18]
        p[KP["right_shoulder"]] = mid + [0.0, -0.02, -0.18]
    frames, reasons = bf.build_with_reasons(skeleton(p))
    frames.validate()
    pose = frames.poses[frame]
    assert pose.quat_wxyz is None and pose.orientation_quality == 0.0 and pose.free_axis is None
    assert reasons[frame] == reason
    others = [n for n in BODY_FRAMES_6D if n != frame and not (frame == "torso" and n == "pelvis")]
    assert all(frames.poses[n].quat_wxyz is not None for n in others if n not in reasons)


def test_missing_origin_and_unknown_positions_stay_nan(bf):
    p = human_pose()
    p[KP["left_ankle"]] = np.nan
    p[KP["right_knee"]] = np.nan
    frames, reasons = bf.build_with_reasons(skeleton(p))
    frames.validate()
    lf = frames.poses["left_foot"]
    assert np.all(np.isnan(lf.position_m)) and lf.position_quality == 0.0
    assert lf.quat_wxyz is not None and reasons["left_foot"] == "origin_missing"   # sole points still give the frame
    rk = frames.poses["right_knee"]
    assert np.all(np.isnan(rk.position_m)) and rk.position_quality == 0.0
    p[KP["left_hip"]] = np.nan
    frames = bf.build(skeleton(p))
    assert frames.poses["pelvis"].quat_wxyz is None and frames.poses["torso"].quat_wxyz is None


def test_point_quality_formula():
    q = load_config("body_frames")["quality"]
    valid = np.array([True, True, True, True, False, True])
    n = np.array([2, 3, 4, 3, 0, 0])
    e = np.array([0.0, 8.0, 2.0, 16.0, np.nan, np.nan])
    got = point_quality(valid, n, e, q)
    want = [2 / 3, 1.0 / 2.0, 1.0 / (1.0 + 0.0625), 1.0 / 5.0, 0.0, q["unsupported_point_quality"]]
    assert np.allclose(got, want, atol=1e-12)


def test_frame_qualities_follow_support_and_geometry(bf):
    p = human_pose()
    good = bf.build(skeleton(p, n_views=3, reproj_px=1.0))
    worse = bf.build(skeleton(p, n_views=2, reproj_px=6.0))
    for name in BODY_FRAMES_6D:
        assert 0.0 < worse.poses[name].orientation_quality < good.poses[name].orientation_quality <= 1.0
    sk = skeleton(p)
    sk.n_views[KP["left_hip"]] = 0                                  # held by a filter, not triangulated
    sk.reproj_px[KP["left_hip"]] = np.nan
    held = bf.build(sk)
    assert math.isclose(held.poses["pelvis"].position_quality, 0.1) and held.poses["pelvis"].orientation_quality <= 0.1
    tilted = p.copy()                                               # 25 deg between hand axis and MCP line
    w = tilted[KP["left_wrist"]]
    mid = 0.5 * (tilted[KP["left_index_mcp"]] + tilted[KP["left_pinky_mcp"]])
    axis = (mid - w) / np.linalg.norm(mid - w)
    lat = tilted[KP["left_index_mcp"]] - mid
    phi = math.radians(65.0)                                        # lateral turned 65 deg towards the axis
    lat_t = np.linalg.norm(lat) * (math.cos(phi) * lat / np.linalg.norm(lat) + math.sin(phi) * axis)
    tilted[KP["left_index_mcp"]] = mid + lat_t
    tilted[KP["left_pinky_mcp"]] = mid - lat_t
    hq = bf.build(skeleton(tilted)).poses["left_hand"].orientation_quality
    assert math.isclose(hq, (25.0 - 15.0) / (45.0 - 15.0) * 1.0 / (1.0 + (1.5 / 8.0) ** 2), rel_tol=1e-6)


def test_malformed_input_raises(bf):
    sk = skeleton(human_pose())
    sk.points_m = np.zeros((26, 3))
    with pytest.raises(ValueError):
        bf.build(sk)
    with pytest.raises(ValueError):
        GramSchmidtBodyFrames({**load_config("body_frames"), "min_axis_angle_deg": 60.0})
