"""Ported from g1_imitation/core/synthetic_human.py::synthesize_human_27_pose (git 97c45ce + working tree 2026-11-11).
Changes: golden-27 indices from g1_teleop.contracts.keypoints; hands follow the anatomical convention of the contract
BodyPose docstring (palm_forward=True: arms hanging, palms forward, index MCP lateral) as an option; helpers that wrap
points into contract Skeleton3D messages. World W: +X forward, +Y left, +Z up, floor z = 0, metres.
The other retarget tests import these helpers; the tests below check the generator itself.


Synthetic golden-27 human poses for the retargeting tests (simulated inputs only, never a perception substitute)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS
from g1_teleop.contracts.messages import Skeleton3D


def _unit(v, fallback):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not np.all(np.isfinite(v)) or n < 1e-8:
        fb = np.asarray(fallback, dtype=np.float64)
        return fb / np.linalg.norm(fb)
    return v / n


def human_pose(height_m=1.75, squat_depth_m=0.0, torso_pitch_rad=0.0, torso_yaw_rad=0.0, torso_roll_rad=0.0,
               l_arm_dir=None, r_arm_dir=None, l_forearm_dir=None, r_forearm_dir=None, root_xy_m=None,
               t_pose=False, palm_forward=False, root_z_offset_m=0.0, l_foot_offset_m=None, r_foot_offset_m=None):
    """(27, 3) physically consistent skeleton (same geometry as the old synthesize_human_27_pose)."""
    s = height_m / 1.75
    w_hip, l_thigh, l_calf, h_ankle = 0.105 * s, 0.43 * s, 0.42 * s, 0.04 * s
    l_spine, w_sh, l_uarm, l_farm = 0.48 * s, 0.18 * s, 0.29 * s, 0.26 * s
    xy = np.zeros(2) if root_xy_m is None else np.asarray(root_xy_m, dtype=np.float64)
    leg = l_thigh + l_calf
    pelvis_z = h_ankle + leg - float(np.clip(squat_depth_m, 0.0, 0.55 * leg))
    p_pelvis = np.array([xy[0], xy[1], pelvis_z])
    R_yaw = Rotation.from_euler("z", torso_yaw_rad).as_matrix()
    R_torso = Rotation.from_euler("zyx", [torso_yaw_rad, torso_pitch_rad, torso_roll_rad]).as_matrix()
    l_hip = p_pelvis + R_yaw @ np.array([0.0, w_hip, 0.0])
    r_hip = p_pelvis + R_yaw @ np.array([0.0, -w_hip, 0.0])
    lo = np.zeros(3) if l_foot_offset_m is None else np.asarray(l_foot_offset_m, dtype=np.float64)
    ro = np.zeros(3) if r_foot_offset_m is None else np.asarray(r_foot_offset_m, dtype=np.float64)
    l_ank = np.array([xy[0], xy[1], h_ankle]) + R_yaw @ (np.array([0.0, w_hip, 0.0]) + lo)
    r_ank = np.array([xy[0], xy[1], h_ankle]) + R_yaw @ (np.array([0.0, -w_hip, 0.0]) + ro)

    def knee_of(hip, ank):
        vec = ank - hip
        d = float(np.linalg.norm(vec))
        dmax = l_thigh + l_calf - 1e-5
        if d >= dmax:
            ank[:] = hip + dmax * vec / max(d, 1e-8)
            d = dmax
        d = max(d, abs(l_thigh - l_calf) + 1e-5)
        u = (ank - hip) / d
        ca = float(np.clip((l_thigh ** 2 + d ** 2 - l_calf ** 2) / (2.0 * l_thigh * d), -1.0, 1.0))
        sa = float(np.sqrt(max(0.0, 1.0 - ca ** 2)))
        fwd = R_yaw[:, 0]
        bend = fwd - np.dot(fwd, u) * u
        nb = float(np.linalg.norm(bend))
        bend = R_yaw[:, 2] if nb < 1e-6 else bend / nb
        return hip + l_thigh * (ca * u + sa * bend)

    l_knee, r_knee = knee_of(l_hip, l_ank), knee_of(r_hip, r_ank)
    neck = p_pelvis + R_torso @ np.array([0.0, 0.0, l_spine])
    l_sh, r_sh = neck + R_torso @ np.array([0.0, w_sh, 0.0]), neck + R_torso @ np.array([0.0, -w_sh, 0.0])
    nose = neck + R_torso @ np.array([0.08 * s, 0.0, 0.18 * s])
    if t_pose:
        u_lu = u_lf = R_torso @ np.array([0.0, 1.0, 0.0])
        u_ru = u_rf = R_torso @ np.array([0.0, -1.0, 0.0])
    elif palm_forward:
        u_lu = u_lf = R_torso @ np.array([0.0, 0.0, -1.0])
        u_ru = u_rf = R_torso @ np.array([0.0, 0.0, -1.0])
    else:
        u_lu = R_torso @ _unit([0.05, 0.15, -0.98] if l_arm_dir is None else l_arm_dir, [0, 0, -1])
        u_ru = R_torso @ _unit([0.05, -0.15, -0.98] if r_arm_dir is None else r_arm_dir, [0, 0, -1])
        u_lf = R_torso @ _unit([0.85, 0.0, -0.52] if l_forearm_dir is None else l_forearm_dir, [1, 0, 0])
        u_rf = R_torso @ _unit([0.85, 0.0, -0.52] if r_forearm_dir is None else r_forearm_dir, [1, 0, 0])
    l_el, r_el = l_sh + l_uarm * u_lu, r_sh + l_uarm * u_ru
    l_wr, r_wr = l_el + l_farm * u_lf, r_el + l_farm * u_rf

    def foot(ank, left):
        gz = ank[2] - h_ankle
        base = np.array([ank[0], ank[1], gz])
        heel = base + R_yaw @ np.array([-0.05 * s, 0.0, 0.0])
        big = base + R_yaw @ np.array([0.13 * s, (-0.03 if left else 0.03) * s, 0.0])      # big toe medial
        small = base + R_yaw @ np.array([0.13 * s, (0.03 if left else -0.03) * s, 0.0])
        return big, small, heel

    def hand(wr, u_fore, left):
        if palm_forward:                    # contract anatomical pose: index MCP lateral, palm facing +X_torso
            lat = R_torso[:, 1] * (1.0 if left else -1.0)
            return wr + 0.08 * s * u_fore + 0.025 * s * lat, wr + 0.08 * s * u_fore - 0.025 * s * lat
        lat = np.cross(R_torso[:, 2], u_fore)
        lat = R_torso[:, 1] if np.linalg.norm(lat) < 1e-5 else lat / np.linalg.norm(lat)
        if left:
            return wr + 0.08 * s * u_fore + 0.025 * s * lat, wr + 0.08 * s * u_fore - 0.025 * s * lat
        return wr + 0.08 * s * u_fore - 0.025 * s * lat, wr + 0.08 * s * u_fore + 0.025 * s * lat

    out = np.zeros((NUM_KEYPOINTS, 3))
    put = lambda n, v: out.__setitem__(KP[n], v)          # noqa: E731
    put("nose", nose)
    put("left_eye", nose + R_torso @ np.array([-0.02 * s, 0.03 * s, 0.03 * s]))
    put("right_eye", nose + R_torso @ np.array([-0.02 * s, -0.03 * s, 0.03 * s]))
    put("left_ear", nose + R_torso @ np.array([-0.07 * s, 0.07 * s, 0.01 * s]))
    put("right_ear", nose + R_torso @ np.array([-0.07 * s, -0.07 * s, 0.01 * s]))
    for name, v in (("left_shoulder", l_sh), ("right_shoulder", r_sh), ("left_elbow", l_el), ("right_elbow", r_el),
                    ("left_wrist", l_wr), ("right_wrist", r_wr), ("left_hip", l_hip), ("right_hip", r_hip),
                    ("left_knee", l_knee), ("right_knee", r_knee), ("left_ankle", l_ank), ("right_ankle", r_ank)):
        put(name, v)
    for side, ank, left in (("left", l_ank, True), ("right", r_ank, False)):
        big, small, heel = foot(ank, left)
        put(f"{side}_big_toe", big)
        put(f"{side}_small_toe", small)
        put(f"{side}_heel", heel)
    for side, wr, uf, left in (("left", l_wr, u_lf, True), ("right", r_wr, u_rf, False)):
        imcp, pmcp = hand(wr, uf, left)
        put(f"{side}_index_mcp", imcp)
        put(f"{side}_pinky_mcp", pmcp)
    out[:, 2] += float(root_z_offset_m)
    return out


def skeleton(points, t_s=0.0, seq=0, n_views=3, reproj_px=1.5, tracking_state=None) -> Skeleton3D:
    """Contract Skeleton3D from points (NaN rows = invalid)."""
    p = np.asarray(points, dtype=np.float64).copy()
    valid = np.all(np.isfinite(p), axis=1)
    p[~valid] = np.nan
    nv = np.where(valid, n_views, 0).astype(np.int64)
    rp = np.where(valid & (nv >= 2), float(reproj_px), np.nan)
    if tracking_state is None:
        trunk = [KP[n] for n in ("left_hip", "right_hip", "left_shoulder", "right_shoulder")]
        tracking_state = "OK" if valid[trunk].all() else "LOST"
    return Skeleton3D(seq=int(seq), t_capture_s=float(t_s), points_m=p, valid=valid, n_views=nv, reproj_px=rp,
                      tracking_state=tracking_state, filtered="none", backend="synthetic")


def sequence(points_seq, fps=30.0, t0=1.0 / 30.0, **kw) -> list[Skeleton3D]:
    return [skeleton(p, t0 + k / fps, seq=k, **kw) for k, p in enumerate(points_seq)]


def still(n=45, **kw) -> np.ndarray:
    return np.repeat(human_pose(**kw)[None], n, axis=0)


# ---- tests of the generator itself ------------------------------------------------------------------------------------
def test_left_is_plus_y_and_feet_on_floor():
    p = human_pose()
    for name in ("shoulder", "hip", "ankle", "wrist", "heel"):
        assert p[KP[f"left_{name}"], 1] > 0.0 > p[KP[f"right_{name}"], 1], name
    soles = p[[KP[n] for n in ("left_heel", "left_big_toe", "left_small_toe")], 2]
    assert np.allclose(soles, 0.0, atol=2e-5)          # straight legs: the knee solver clamps by 1e-5 m
    assert p[KP["nose"], 0] > p[KP["left_ear"], 0]                       # facing +X


def test_palm_forward_hands_have_lateral_index_mcp():
    p = human_pose(palm_forward=True)
    assert p[KP["left_index_mcp"], 1] > p[KP["left_pinky_mcp"], 1]
    assert p[KP["right_index_mcp"], 1] < p[KP["right_pinky_mcp"], 1]
    assert p[KP["left_index_mcp"], 2] < p[KP["left_wrist"], 2]


def test_skeleton_wrapper_validates_and_marks_missing():
    p = human_pose()
    p[KP["left_elbow"]] = np.nan
    sk = skeleton(p, 0.5)
    sk.validate()
    assert not sk.valid[KP["left_elbow"]] and sk.n_views[KP["left_elbow"]] == 0 and sk.tracking_state == "OK"
    p[KP["left_hip"]] = np.nan
    assert skeleton(p, 0.6).tracking_state == "LOST"
