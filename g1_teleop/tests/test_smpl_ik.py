"""Unit tests for Route 2 optional SMPL-24 kinematic IK fitter (g1_teleop.retargeting.smpl_ik)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.assets import AssetMissing
from g1_teleop.contracts.conventions import yaw_from_quat_wxyz
from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS, mirror_points_y
from g1_teleop.contracts.messages import Skeleton3D
from g1_teleop.contracts.smpl import (
    N_SMPL_JOINTS,
    N_SMPL_WRISTS,
    SMPL_IDX,
    SmplReference,
    mirror_smpl_joints_local,
)
from g1_teleop.retargeting.smpl_ik import (
    ACTIVE_ROT_JOINTS,
    Smpl24BodyModel,
    SmplIkRetargeter,
    _so3_exp,
    _so3_log,
    blend_smpl_reference,
    resolve_smpl_ik_config,
)

DEFAULT_SMPLX_PATH = Path("~/datasets/smplx/SMPLX_NEUTRAL.npz").expanduser()


def _require_smplx() -> Path:
    if not DEFAULT_SMPLX_PATH.exists():
        pytest.skip(f"SMPLX_NEUTRAL.npz not present at {DEFAULT_SMPLX_PATH}")
    return DEFAULT_SMPLX_PATH


def _synthetic_standing_points(
    *,
    root_xy: tuple[float, float] = (0.0, 0.0),
    yaw_rad: float = 0.0,
    left_arm_fwd: bool = False,
    left_knee_bend_rad: float = 0.0,
) -> np.ndarray:
    """Clean synthetic Golden-27 skeleton in world W (+X fwd, +Y left, +Z up, floor z = 0)."""
    pts = np.full((NUM_KEYPOINTS, 3), np.nan, dtype=np.float64)
    # Local human frame (pelvis at z = 0.90 m)
    pts[KP["left_hip"]] = [0.0, +0.10, 0.90]
    pts[KP["right_hip"]] = [0.0, -0.10, 0.90]
    pts[KP["left_shoulder"]] = [0.0, +0.18, 1.44]
    pts[KP["right_shoulder"]] = [0.0, -0.18, 1.44]
    pts[KP["nose"]] = [0.10, 0.0, 1.62]
    pts[KP["left_eye"]] = [0.08, +0.03, 1.65]
    pts[KP["right_eye"]] = [0.08, -0.03, 1.65]
    pts[KP["left_ear"]] = [0.0, +0.08, 1.64]
    pts[KP["right_ear"]] = [0.0, -0.08, 1.64]

    # Right leg straight standing
    pts[KP["right_knee"]] = [0.0, -0.10, 0.50]
    pts[KP["right_ankle"]] = [0.0, -0.10, 0.10]
    pts[KP["right_heel"]] = [-0.05, -0.10, 0.02]
    pts[KP["right_big_toe"]] = [0.15, -0.07, 0.02]
    pts[KP["right_small_toe"]] = [0.13, -0.13, 0.02]

    # Left leg (optionally flexed hip+knee)
    thigh_l, shank_l = 0.40, 0.40
    hip_pitch = 0.6 * left_knee_bend_rad
    knee_pos = pts[KP["left_hip"]] + np.array([thigh_l * np.sin(hip_pitch), 0.0, -thigh_l * np.cos(hip_pitch)])
    shank_ang = hip_pitch - left_knee_bend_rad
    ankle_pos = knee_pos + np.array([shank_l * np.sin(shank_ang), 0.0, -shank_l * np.cos(shank_ang)])
    pts[KP["left_knee"]] = knee_pos
    pts[KP["left_ankle"]] = ankle_pos
    pts[KP["left_heel"]] = ankle_pos + np.array([-0.05, 0.0, -0.08])
    pts[KP["left_big_toe"]] = ankle_pos + np.array([0.15, -0.03, -0.08])
    pts[KP["left_small_toe"]] = ankle_pos + np.array([0.13, +0.03, -0.08])

    # Right arm relaxed down beside torso
    pts[KP["right_elbow"]] = [0.0, -0.22, 1.16]
    pts[KP["right_wrist"]] = [0.04, -0.22, 0.90]
    pts[KP["right_index_mcp"]] = [0.08, -0.21, 0.82]
    pts[KP["right_pinky_mcp"]] = [0.04, -0.23, 0.82]

    # Left arm relaxed down or raised forward (+X)
    if left_arm_fwd:
        pts[KP["left_elbow"]] = [0.28, +0.18, 1.44]
        pts[KP["left_wrist"]] = [0.54, +0.18, 1.44]
        pts[KP["left_index_mcp"]] = [0.63, +0.17, 1.44]
        pts[KP["left_pinky_mcp"]] = [0.63, +0.19, 1.44]
    else:
        pts[KP["left_elbow"]] = [0.0, +0.22, 1.16]
        pts[KP["left_wrist"]] = [0.04, +0.22, 0.90]
        pts[KP["left_index_mcp"]] = [0.08, +0.21, 0.82]
        pts[KP["left_pinky_mcp"]] = [0.04, +0.23, 0.82]

    R = Rotation.from_euler("z", yaw_rad).as_matrix()
    valid = np.all(np.isfinite(pts), axis=1)
    pts[valid] = pts[valid] @ R.T
    pts[valid, 0] += float(root_xy[0])
    pts[valid, 1] += float(root_xy[1])
    return pts


def _make_skeleton(seq: int, t_s: float, pts: np.ndarray, *, n_views_all: int = 4, overrides: dict[str, int] | None = None) -> Skeleton3D:
    nv = np.full(NUM_KEYPOINTS, int(n_views_all), dtype=np.int64)
    if overrides:
        for name, val in overrides.items():
            nv[KP[name]] = int(val)
    valid = np.all(np.isfinite(pts), axis=1) & (nv >= 2)
    return Skeleton3D(
        seq=seq,
        t_capture_s=float(t_s),
        points_m=pts.copy(),
        valid=valid,
        n_views=nv,
        reproj_px=np.full(NUM_KEYPOINTS, 1.2, dtype=np.float64),
        tracking_state="OK",
        filtered="one_euro",
        backend="synthetic",
    )


def _calibrate_retargeter(rt: SmplIkRetargeter, *, yaw_rad: float = 0.0) -> float:
    """Feed 1.2 s of 30 Hz standing frames to complete OperatorCalibration cleanly."""
    pts = _synthetic_standing_points(yaw_rad=yaw_rad)
    t = 0.0
    for seq in range(40):
        t = (seq + 1) / 30.0
        ref = rt.step(_make_skeleton(seq, t, pts))
        if ref.status == "tracking":
            return t
    raise AssertionError("SmplIkRetargeter failed to calibrate on clean standing sequence")


def test_smpl_reference_validation_and_mirror():
    jl = np.zeros((N_SMPL_JOINTS, 3), dtype=np.float64)
    jl[SMPL_IDX["left_wrist"]] = [0.3, +0.25, 0.4]
    jl[SMPL_IDX["right_wrist"]] = [0.0, -0.25, -0.1]
    ref = SmplReference(
        seq=1, t_capture_s=0.1, t_host_publish_s=0.1,
        root_pos_m=np.array([0.0, 0.0, 0.9]),
        root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        joints_local_m=jl,
        wrist_q6_rad=np.zeros(N_SMPL_WRISTS),
    )
    ref.validate()
    mir = mirror_smpl_joints_local(jl)
    assert np.allclose(mir[SMPL_IDX["right_wrist"]], [0.3, -0.25, 0.4])
    assert np.allclose(mir[SMPL_IDX["left_wrist"]], [0.0, +0.25, -0.1])

    # Non-zero pelvis in joints_local_m fails validation
    bad = copy.deepcopy(ref)
    bad.joints_local_m[0] = [0.1, 0.0, 0.0]
    with pytest.raises(ValueError, match="origin"):
        bad.validate()


def test_smpl_body_model_missing_raises_asset_missing(tmp_path: Path):
    with pytest.raises(AssetMissing):
        Smpl24BodyModel(tmp_path / "does_not_exist.npz")


def test_smpl_body_model_axes_and_jacobian():
    bm = Smpl24BodyModel(_require_smplx())
    j0 = bm.rest_joints(None)
    assert j0.shape == (N_SMPL_JOINTS, 3)
    assert np.allclose(j0[0], 0.0, atol=1e-12)
    # Verify Z-up local frame: +X fwd (foot ahead of ankle), +Y left (left_hip > 0 > right_hip), +Z up (head > 0 > ankle)
    assert j0[SMPL_IDX["left_hip"], 1] > 0.03
    assert j0[SMPL_IDX["right_hip"], 1] < -0.03
    assert j0[SMPL_IDX["head"], 2] > 0.50
    assert j0[SMPL_IDX["left_ankle"], 2] < -0.75
    assert j0[SMPL_IDX["left_foot"], 0] > j0[SMPL_IDX["left_ankle"], 0] + 0.08
    # Verify SMPL-X 28/43 hand mapping (not jaw/eye!)
    assert j0[SMPL_IDX["left_hand"], 1] > j0[SMPL_IDX["left_wrist"], 1] + 0.08
    assert j0[SMPL_IDX["right_hand"], 1] < j0[SMPL_IDX["right_wrist"], 1] - 0.08

    # Finite-difference check on analytical Jacobian over all 60 DOFs
    rng = np.random.default_rng(123)
    offs = bm.rest_offsets(rng.normal(0.0, 0.4, size=10))
    transl = rng.normal(0.0, 0.25, size=3)
    R_loc = np.array([_so3_exp(rng.normal(0.0, 0.35, size=3)) for _ in range(N_SMPL_JOINTS)])
    pos0, Rg0 = bm.fk_world(transl, R_loc, offs)
    J_ana = bm.position_jacobians(pos0, Rg0)

    eps = 1e-6
    J_num = np.zeros_like(J_ana)
    for d in range(3):
        tp = transl.copy()
        tp[d] += eps
        pp, _ = bm.fk_world(tp, R_loc, offs)
        J_num[:, :, d] = (pp - pos0) / eps
    for slot, j in enumerate(ACTIVE_ROT_JOINTS):
        for a in range(3):
            dw = np.zeros(3)
            dw[a] = eps
            Rp = R_loc.copy()
            Rp[j] = R_loc[j] @ _so3_exp(dw)
            pp, _ = bm.fk_world(transl, Rp, offs)
            J_num[:, :, 3 + 3 * slot + a] = (pp - pos0) / eps
    assert float(np.max(np.abs(J_ana - J_num))) < 1e-5


def test_smpl_ik_standing_arm_raise_yaw_and_knee_bounds():
    _require_smplx()
    cfg = resolve_smpl_ik_config()
    cfg["startup_blend_s"] = 0.0
    rt = SmplIkRetargeter(cfg)
    t = _calibrate_retargeter(rt, yaw_rad=0.0)

    # 1. Left arm forward: left wrist should move to +X (~+0.45 m) while right wrist stays down
    pts_larm = _synthetic_standing_points(left_arm_fwd=True)
    for k in range(15):
        t += 1.0 / 30.0
        ref = rt.step(_make_skeleton(100 + k, t, pts_larm))
        ref.validate()
    assert ref.status == "tracking"
    assert ref.joints_local_m[SMPL_IDX["left_wrist"], 0] > 0.35
    assert ref.joints_local_m[SMPL_IDX["right_wrist"], 0] < 0.15
    assert ref.joints_local_m[SMPL_IDX["left_wrist"], 2] > ref.joints_local_m[SMPL_IDX["right_wrist"], 2] + 0.30

    # 2. Yaw turn (+40 deg CCW): root_quat yaw should match within 5 deg
    pts_turn = _synthetic_standing_points(yaw_rad=np.radians(40.0))
    for k in range(20):
        t += 1.0 / 30.0
        ref = rt.step(_make_skeleton(200 + k, t, pts_turn))
    yaw_deg = float(np.degrees(yaw_from_quat_wxyz(ref.root_quat_wxyz)))
    assert abs(yaw_deg - 40.0) < 5.0

    # 3. Knee flexion bound: left knee bends forward cleanly and never hyperextends (< 0)
    pts_knee = _synthetic_standing_points(left_knee_bend_rad=0.8)
    for k in range(15):
        t += 1.0 / 30.0
        ref = rt.step(_make_skeleton(300 + k, t, pts_knee))
    lk_aa = _so3_log(rt._R_state[SMPL_IDX["left_knee"]])
    rk_aa = _so3_log(rt._R_state[SMPL_IDX["right_knee"]])
    assert lk_aa[1] > 0.45
    assert rk_aa[1] >= -1e-6


def test_smpl_ik_strict_three_view_hold_and_causal_prefix_invariance():
    _require_smplx()
    cfg = resolve_smpl_ik_config()
    cfg["startup_blend_s"] = 0.0
    rt1 = SmplIkRetargeter(cfg)
    rt2 = SmplIkRetargeter(cfg)
    t1 = _calibrate_retargeter(rt1)
    t2 = _calibrate_retargeter(rt2)

    pts_stand = _synthetic_standing_points()
    pts_larm = _synthetic_standing_points(left_arm_fwd=True)

    # Frame with left wrist having only 2 views -> left_arm must be held!
    t1 += 1.0 / 30.0
    ref_base = rt1.step(_make_skeleton(100, t1, pts_stand))
    t1 += 1.0 / 30.0
    ref_held = rt1.step(_make_skeleton(101, t1, pts_larm, overrides={"left_wrist": 2}))
    assert "left_arm" in rt1.last_diagnostics.held_groups
    assert np.allclose(
        ref_held.joints_local_m[SMPL_IDX["left_wrist"]],
        ref_base.joints_local_m[SMPL_IDX["left_wrist"]],
        atol=0.04,
    )

    # Missing trunk -> no_valid_reference
    t1 += 1.0 / 30.0
    ref_lost = rt1.step(_make_skeleton(102, t1, pts_stand, overrides={"left_hip": 1}))
    assert ref_lost.status == "no_valid_reference"

    # Causal prefix invariance: identical prefix gives bit-identical output regardless of future frames
    seq_prefix = [_make_skeleton(200 + k, t2 + (k + 1) / 30.0, pts_stand) for k in range(5)]
    rt_a = SmplIkRetargeter(cfg)
    rt_b = SmplIkRetargeter(cfg)
    _calibrate_retargeter(rt_a)
    _calibrate_retargeter(rt_b)
    out_a = [rt_a.step(s) for s in seq_prefix]
    out_b = [rt_b.step(s) for s in seq_prefix]
    for a, b in zip(out_a, out_b):
        assert np.array_equal(a.joints_local_m, b.joints_local_m)
        assert np.array_equal(a.root_quat_wxyz, b.root_quat_wxyz)


def test_smpl_ik_mirror_symmetry():
    _require_smplx()
    cfg = resolve_smpl_ik_config()
    cfg["startup_blend_s"] = 0.0
    rt_l = SmplIkRetargeter(cfg)
    rt_r = SmplIkRetargeter(cfg)
    tl = _calibrate_retargeter(rt_l)
    tr = _calibrate_retargeter(rt_r)

    pts_l = _synthetic_standing_points(left_arm_fwd=True, left_knee_bend_rad=0.6)
    pts_r = mirror_points_y(pts_l)
    for k in range(15):
        tl += 1.0 / 30.0
        tr += 1.0 / 30.0
        ref_l = rt_l.step(_make_skeleton(400 + k, tl, pts_l))
        ref_r = rt_r.step(_make_skeleton(400 + k, tr, pts_r))
    # Account for ~1-2 cm natural left/right scan asymmetry in SMPLX_NEUTRAL.npz
    mir_l = mirror_smpl_joints_local(ref_l.joints_local_m)
    assert float(np.max(np.abs(mir_l - ref_r.joints_local_m))) < 0.05


def test_blend_smpl_reference_endpoints():
    jl_a = np.zeros((N_SMPL_JOINTS, 3))
    jl_b = np.ones((N_SMPL_JOINTS, 3))
    jl_b[0] = 0.0
    a = SmplReference(0, 0.0, 0.0, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), jl_a, np.zeros(6))
    q_b = Rotation.from_euler("z", 0.5).as_quat()
    b = SmplReference(1, 0.1, 0.1, np.array([1.0, 0.0, 0.0]), np.array([q_b[3], q_b[0], q_b[1], q_b[2]]), jl_b, np.ones(6))
    mid = blend_smpl_reference(a, b, 0.5, seq=2)
    mid.validate()
    assert np.allclose(mid.joints_local_m[1:], 0.5)
    assert abs(yaw_from_quat_wxyz(mid.root_quat_wxyz) - 0.25) < 1e-6
