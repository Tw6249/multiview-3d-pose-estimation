"""Unit & integration tests for the three 2-view anisotropic MHE teleoperation routes:
  - Shared pure-NumPy core (`g1_teleop.retargeting.anisotropic_mhe`): runs in BOTH vision Py3.11 & robot Py3.10.
  - Contract & perception covariance flow (`Skeleton3D.covariance_m2` + `Perception3DPipeline`).
  - Route 1 (`gmr_mhe`: GmrMheRetargeter, `configs/retarget_gmr_mhe.json`): vision runtime (mink/mujoco).
  - Routes 2 & 3 (`smpl_ik_v2`: SmplIkV2Retargeter `neutral_beta` & `fitted_beta`, `configs/retarget_smpl_ik_v2.json`):
    pure NumPy/SciPy (runs in BOTH vision Py3.11 & robot Py3.10 whenever SMPLX_NEUTRAL.npz exists).
  - Runtime / CLI / Launcher wiring (`vision_process`, `run_vision`, `g1_launcher`, `g1ctl`, `smpl_sonic_benchmark`).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS, mirror_points_y
from g1_teleop.contracts.messages import REFERENCE_SOURCE_CODES, Skeleton3D, pack_reference, unpack_reference
from g1_teleop.contracts.smpl import mirror_smpl_joints_local, pack_smpl_reference, unpack_smpl_reference
from g1_teleop.retargeting.anisotropic_mhe import (
    Pelvis6dMheSolver,
    anisotropic_weight_and_prec,
    gate_two_view_legs,
    so3_exp,
    so3_log,
)
from g1_teleop.retargeting.operator_calibration import OperatorCalibrationResult
from g1_teleop.retargeting.smpl_ik_v2 import SmplIkV2Retargeter, resolve_smpl_ik_v2_config
from g1_teleop.tests.test_smpl_ik import _make_skeleton, _require_smplx, _synthetic_standing_points


def _anisotropic_cov(ray_dir: np.ndarray, sigma_ray: float = 0.08, sigma_lat: float = 0.01) -> np.ndarray:
    """Build a 3x3 covariance matrix with large uncertainty along `ray_dir` and tight lateral uncertainty."""
    u = np.asarray(ray_dir, dtype=np.float64)
    u = u / np.linalg.norm(u)
    P_ray = np.outer(u, u)
    P_lat = np.eye(3) - P_ray
    return (sigma_ray ** 2) * P_ray + (sigma_lat ** 2) * P_lat


def _dummy_cal_result() -> OperatorCalibrationResult:
    return OperatorCalibrationResult(
        t_start_s=0.0,
        t_end_s=1.0,
        n_samples=30,
        segment_lengths_m={
            "left_thigh": 0.40,
            "right_thigh": 0.40,
            "left_shank": 0.40,
            "right_shank": 0.40,
            "left_upper_arm": 0.28,
            "right_upper_arm": 0.28,
            "left_forearm": 0.26,
            "right_forearm": 0.26,
            "hip_width": 0.20,
            "shoulder_width": 0.36,
        },
        segment_sample_counts={
            "left_thigh": 30,
            "right_thigh": 30,
            "left_shank": 30,
            "right_shank": 30,
        },
        standing_hip_height_m=0.90,
        torso_length_m=0.54,
        floor_offset_m=0.02,
        human_leg_length_m=0.80,
        robot_leg_length_m=0.64,
    )


# ---- 1. Shared pure-NumPy anisotropic MHE & covariance contract tests ------------------------------------------------
def test_so3_rodrigues_round_trip_and_anisotropic_weights():
    rng = np.random.default_rng(11)
    for _ in range(30):
        w = rng.normal(size=3)
        w = w / np.linalg.norm(w) * rng.uniform(0.0, math.pi - 1e-3)
        R = so3_exp(w)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
        assert np.allclose(so3_exp(so3_log(R)), R, atol=1e-10)
    assert np.allclose(so3_log(so3_exp(np.zeros(3))), np.zeros(3), atol=1e-12)

    # Anisotropy: stiffness along uncertain ray (X) must be much lower than along vertical Z
    cov = _anisotropic_cov(np.array([1.0, 0.0, 0.0]), sigma_ray=0.09, sigma_lat=0.008)
    W, Om = anisotropic_weight_and_prec(cov, w_base=1000.0, sigma_ref_m=0.020)
    assert W.shape == (3, 3) and Om.shape == (3, 3)
    assert np.allclose(W, W.T) and np.allclose(Om, Om.T)
    assert W[2, 2] > 8.0 * W[0, 0]
    assert Om[2, 2] > 10.0 * Om[0, 0]

    # Graceful fallback on None / NaN covariance
    W_none, Om_none = anisotropic_weight_and_prec(None, w_base=100.0, sigma_ref_m=0.020)
    assert np.all(np.isfinite(W_none)) and np.all(np.isfinite(Om_none))
    W_nan, _ = anisotropic_weight_and_prec(np.full((3, 3), np.nan), w_base=100.0, sigma_ref_m=0.020)
    assert np.allclose(W_none, W_nan)


def test_pelvis_6d_mhe_rejects_single_frame_spike_and_tracks_constant_turn():
    mhe = Pelvis6dMheSolver(horizon=8)
    dt = 0.02
    omega_z = math.radians(60.0)   # 60 deg/s steady yaw turn
    # Steady 60 deg/s turn for 20 frames, then inject a 15 deg roll spike on frame 20
    last_yaw_err = 0.0
    for k in range(20):
        t = k * dt
        p = np.array([0.5 * t, 0.0, 0.90])
        R = Rotation.from_euler("z", omega_z * t).as_matrix()
        p_sm, R_sm = mhe.push_and_solve(p, R, t)
        assert np.linalg.norm(p_sm - p) < 0.015
        last_yaw_err = math.degrees(float(np.linalg.norm(so3_log(R.T @ R_sm))))
    assert last_yaw_err < 1.0  # near-zero lag on constant angular velocity turn

    # Inject 15 deg roll spike on newest frame
    t_spike = 20 * dt
    R_true = Rotation.from_euler("z", omega_z * t_spike).as_matrix()
    R_spike = R_true @ Rotation.from_euler("x", math.radians(15.0)).as_matrix()
    _, R_sm = mhe.push_and_solve(np.array([0.5 * t_spike, 0.0, 0.90]), R_spike, t_spike)
    err_deg = math.degrees(float(np.linalg.norm(so3_log(R_true.T @ R_sm))))
    assert err_deg < 10.0  # Cauchy + acceleration prior visibly suppresses the 15 deg spike

    # Long time gap (> 0.25 s) resets horizon cleanly
    R_after = Rotation.from_euler("z", 1.2).as_matrix()
    p_after, R_out = mhe.push_and_solve(np.array([2.0, 1.0, 0.9]), R_after, t_spike + 1.0)
    assert np.allclose(p_after, [2.0, 1.0, 0.9])
    assert np.allclose(R_out, R_after, atol=1e-9)


def test_gate_two_view_legs_strictly_respects_calibration_and_body_groups():
    pts = _synthetic_standing_points()
    cal = _dummy_cal_result()

    # 2-view everywhere except hips
    overrides = {
        "right_knee": 2, "right_ankle": 2, "right_big_toe": 2,
        "right_elbow": 2, "right_wrist": 2, "nose": 2, "left_shoulder": 2,
    }
    sk = _make_skeleton(1, 0.1, pts, n_views_all=4, overrides=overrides)

    # Uncalibrated -> NEVER upgrades anything
    mask0, used0 = gate_two_view_legs(sk, cal, calibrated=False)
    assert not np.any(mask0) and used0 == ()

    # Calibrated -> upgrades ONLY right_knee and right_ankle (NEVER toes, arms, shoulder, nose)
    mask1, used1 = gate_two_view_legs(sk, cal, calibrated=True)
    assert set(used1) == {"right_knee", "right_ankle"}
    assert mask1[KP["right_knee"]] and mask1[KP["right_ankle"]]
    for forbidden in ("right_big_toe", "right_elbow", "right_wrist", "nose", "left_shoulder"):
        assert not mask1[KP[forbidden]]

    # Implausible bone length (shank stretched +40%) -> rejects right_ankle
    pts_bad = pts.copy()
    pts_bad[KP["right_ankle"], 2] -= 0.18
    sk_bad = _make_skeleton(2, 0.2, pts_bad, n_views_all=4, overrides={"right_ankle": 2})
    mask_bad, used_bad = gate_two_view_legs(sk_bad, cal, calibrated=True)
    assert not mask_bad[KP["right_ankle"]] and "right_ankle" not in used_bad

    # Bad reprojection error (> 10 px) -> rejects
    sk_rp = _make_skeleton(3, 0.3, pts, n_views_all=4, overrides={"right_ankle": 2})
    sk_rp.reproj_px[KP["right_ankle"]] = 15.0
    mask_rp, _ = gate_two_view_legs(sk_rp, cal, calibrated=True)
    assert not mask_rp[KP["right_ankle"]]

    # Bad minimum eigenvalue (> 8 cm std even on best axis) -> rejects
    cov = np.broadcast_to(np.eye(3) * (0.01 ** 2), (NUM_KEYPOINTS, 3, 3)).copy()
    cov[KP["right_ankle"]] = np.eye(3) * (0.12 ** 2)
    mask_cov, _ = gate_two_view_legs(sk, cal, calibrated=True, cov_m2=cov)
    assert not mask_cov[KP["right_ankle"]]


def test_skeleton3d_covariance_contract_and_source_codes():
    pts = _synthetic_standing_points()
    sk = _make_skeleton(1, 0.1, pts)
    cov = np.full((NUM_KEYPOINTS, 3, 3), np.nan, dtype=np.float64)
    cov[sk.valid] = np.eye(3) * 1e-4
    sk.covariance_m2 = cov
    sk.validate()

    # Invalid keypoint with finite covariance must fail validation
    sk_bad = _make_skeleton(2, 0.2, pts)
    sk_bad.valid[KP["nose"]] = False
    sk_bad.points_m[KP["nose"]] = np.nan
    sk_bad.n_views[KP["nose"]] = 0
    sk_bad.reproj_px[KP["nose"]] = np.nan
    sk_bad.covariance_m2 = np.broadcast_to(np.eye(3) * 1e-4, (NUM_KEYPOINTS, 3, 3)).copy()
    with pytest.raises(ValueError, match="covariance_m2"):
        sk_bad.validate()

    # New source codes round-trip cleanly across robot & SMPL packing
    assert "gmr_mhe" in REFERENCE_SOURCE_CODES and "smpl_ik_v2" in REFERENCE_SOURCE_CODES
    from g1_teleop.contracts.messages import N_JOINTS, RobotReference
    from g1_teleop.contracts.smpl import N_SMPL_JOINTS, N_SMPL_WRISTS, SmplReference
    rr = RobotReference(
        seq=5, t_capture_s=1.0, t_host_publish_s=2.0,
        root_pos_m=np.array([0.0, 0.0, 0.78]), root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        joint_pos_rad=np.zeros(N_JOINTS), root_lin_vel_m_s=np.zeros(3),
        root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS),
        status="tracking", source="gmr_mhe",
    )
    assert unpack_reference(pack_reference(rr)).source == "gmr_mhe"

    sr = SmplReference(
        seq=6, t_capture_s=1.0, t_host_publish_s=2.0,
        root_pos_m=np.array([0.0, 0.0, 0.90]), root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        joints_local_m=np.zeros((N_SMPL_JOINTS, 3)), wrist_q6_rad=np.zeros(N_SMPL_WRISTS),
        status="tracking", source="smpl_ik_v2",
    )
    assert unpack_smpl_reference(pack_smpl_reference(sr)).source == "smpl_ik_v2"


# ---- 2. Routes 2 & 3: SmplIkV2Retargeter (pure NumPy/SciPy; works in Py3.10 & Py3.11) --------------------------------
def test_smpl_ik_v2_profiles_2view_leg_and_invariants():
    _require_smplx()
    cfg_n, m2_cfg, pel_cfg = resolve_smpl_ik_v2_config(output_shape_mode="neutral_beta")
    assert cfg_n["output_shape_mode"] == "neutral_beta" and m2_cfg["recovery_ramp_frames"] == 5 and pel_cfg["horizon"] == 8

    for shape_mode in ("fitted_beta", "neutral_beta"):
        rt = SmplIkV2Retargeter(output_shape_mode=shape_mode)
        assert rt.name == "smpl_ik_v2" and rt.output_shape_mode == shape_mode

        pts_stand = _synthetic_standing_points()
        t = 0.0
        calibrated = False
        for k in range(45):
            t = (k + 1) / 30.0
            sk = _make_skeleton(k, t, pts_stand, n_views_all=4)
            ref = rt.step(sk)
            ref.validate()
            assert ref.source == "smpl_ik_v2"
            if ref.status == "tracking":
                calibrated = True
                break
        assert calibrated

        # Drop right ankle + toes to 2 views with anisotropic covariance:
        # right leg MUST stay tracked (NOT held), while toes remain unobserved (>=3v)
        pts_step = _synthetic_standing_points(left_knee_bend_rad=0.45)
        cov = np.broadcast_to(np.eye(3) * (0.008 ** 2), (NUM_KEYPOINTS, 3, 3)).copy()
        cov[KP["right_ankle"]] = _anisotropic_cov(np.array([1.0, 0.0, 0.0]), sigma_ray=0.07, sigma_lat=0.01)
        sk_2v = _make_skeleton(
            100, t + 0.033, pts_step, n_views_all=4,
            overrides={"right_ankle": 2, "right_heel": 2, "right_big_toe": 2, "right_small_toe": 2},
        )
        sk_2v.covariance_m2 = cov
        ref_2v = rt.step(sk_2v)
        ref_2v.validate()
        assert ref_2v.status == "tracking"
        assert "right_ankle" in rt.last_2v_used
        assert "right_leg" not in rt.last_diagnostics.held_groups

        # Drop right ankle to 1 view (invalid) -> right_leg MUST be held (never invented)
        pts_miss = pts_step.copy()
        pts_miss[KP["right_ankle"]] = np.nan
        sk_miss = _make_skeleton(101, t + 0.066, pts_miss, n_views_all=4, overrides={"right_ankle": 0})
        ref_miss = rt.step(sk_miss)
        ref_miss.validate()
        assert "right_leg" in rt.last_diagnostics.held_groups


def test_smpl_ik_v2_mirror_symmetry_and_determinism():
    _require_smplx()
    pts_stand = _synthetic_standing_points()
    pts_pose = _synthetic_standing_points(left_arm_fwd=True, left_knee_bend_rad=0.5)
    pts_mirror = mirror_points_y(pts_pose)

    def _run_pair(pose_pts):
        rt = SmplIkV2Retargeter(output_shape_mode="neutral_beta")
        t = 0.0
        for k in range(45):
            t = (k + 1) / 30.0
            if rt.step(_make_skeleton(k, t, pts_stand)).status == "tracking":
                break
        for j in range(15):
            t += 1.0 / 30.0
            ref = rt.step(_make_skeleton(100 + j, t, pose_pts))
        return ref

    r_l = _run_pair(pts_pose)
    r_r = _run_pair(pts_mirror)
    r_l_repeat = _run_pair(pts_pose)
    assert np.allclose(r_l.joints_local_m, r_l_repeat.joints_local_m, atol=1e-10)
    # Match test_smpl_ik.py tolerance (SMPLX_NEUTRAL.npz has ~1-2 cm natural L/R scan asymmetry)
    mirrored = mirror_smpl_joints_local(r_l.joints_local_m)
    assert float(np.max(np.abs(mirrored - r_r.joints_local_m))) < 0.05


# ---- 3. Route 1: GmrMheRetargeter & Perception/VisionProcess integration (vision runtime) ----------------------------
def test_gmr_mhe_2view_leg_tracking_and_clean_parity():
    pytest.importorskip("mink")
    pytest.importorskip("mujoco")
    from g1_teleop.retargeting.gmr_backend import GmrRetargeter
    from g1_teleop.retargeting.gmr_mhe import GmrMheRetargeter

    rt_base = GmrRetargeter()
    rt_mhe = GmrMheRetargeter()
    assert rt_mhe.name == "gmr_mhe"

    pts_stand = _synthetic_standing_points()
    t = 0.0
    for k in range(50):
        t = (k + 1) / 30.0
        sk = _make_skeleton(k, t, pts_stand)
        r0 = rt_base.step(sk)
        r1 = rt_mhe.step(sk)
        r1.validate()
        assert r1.source == "gmr_mhe"
        if r0.status == "tracking" and r1.status == "tracking":
            break
    assert r1.status == "tracking"

    # Run 10 clean 4-view frames with mild left knee bend -> parity & knee_min_rad >= 0
    pts_bend = _synthetic_standing_points(left_knee_bend_rad=0.45)
    cov_clean = np.broadcast_to(np.eye(3) * (0.008 ** 2), (NUM_KEYPOINTS, 3, 3)).copy()
    for j in range(10):
        t += 1.0 / 30.0
        sk = _make_skeleton(100 + j, t, pts_bend)
        sk.covariance_m2 = cov_clean
        r0 = rt_base.step(sk)
        r1 = rt_mhe.step(sk)
        r1.validate()
    lk_i, rk_i = rt_mhe.spec.index("left_knee_joint"), rt_mhe.spec.index("right_knee_joint")
    assert r1.joint_pos_rad[lk_i] >= -1e-6 and r1.joint_pos_rad[rk_i] >= -1e-6
    assert abs(float(r1.joint_pos_rad[lk_i] - r0.joint_pos_rad[lk_i])) < math.radians(8.0)

    # Drop right ankle + foot to 2 views -> GMR-MHE keeps tracking right_leg (NOT held) while foot ori stays unknown!
    cov_2v = cov_clean.copy()
    cov_2v[KP["right_ankle"]] = _anisotropic_cov(np.array([1.0, 0.0, 0.0]), sigma_ray=0.07, sigma_lat=0.01)
    sk_2v = _make_skeleton(
        200, t + 1.0 / 30.0, pts_bend, n_views_all=4,
        overrides={"right_ankle": 2, "right_heel": 2, "right_big_toe": 2, "right_small_toe": 2},
    )
    sk_2v.covariance_m2 = cov_2v
    r_2v = rt_mhe.step(sk_2v)
    r_2v.validate()
    assert r_2v.status == "tracking"
    assert "right_ankle" in rt_mhe.last_diagnostics.two_view_bridged
    assert "right_leg" not in rt_mhe.last_diagnostics.held_groups
    assert "right_foot_orientation_unknown" in rt_mhe.last_diagnostics.held_groups


def test_perception_pipeline_attaches_covariance_and_vision_process_supports_all_routes():
    pytest.importorskip("cv2")
    from g1_teleop.perception_3d.pipeline import Perception3DPipeline
    from g1_teleop.perception_3d.synthetic import circular_rig, keypoints2d_from_points, synthesize_human_27_pose
    from g1_teleop.runtime import vision_process as V

    rig = circular_rig()
    pipe = Perception3DPipeline(None, rig)
    X = synthesize_human_27_pose()
    k2d = keypoints2d_from_points(X, rig, confidence=0.9, seq=0, t_capture_s=1.0, backend="synthetic")
    sk = pipe.process_keypoints(k2d)
    sk.validate()
    assert sk.covariance_m2 is not None and sk.covariance_m2.shape == (NUM_KEYPOINTS, 3, 3)
    assert np.all(np.isfinite(sk.covariance_m2[sk.valid]))

    # VisionProcess registry checks
    assert "gmr_mhe" in V.RETARGETERS
    assert "smpl_ik_v2" in V.SMPL_RETARGETERS
    with pytest.raises(ValueError):
        V.make_smpl_retargeter("nonexistent")
    with pytest.raises(ValueError):
        V.make_smpl_retargeter("smpl_ik_v2", output_shape_mode="bad_mode")

    # End-to-end VisionProcess smoke with Route 1 (gmr_mhe) + Route 2 (smpl_ik_v2 neutral_beta)
    pytest.importorskip("mink")
    _require_smplx()
    from g1_teleop.runtime.sources import SyntheticHumanSource, SyntheticKeypointBackend

    cfg = V.load_vision_config()
    cfg["retargeter"] = "gmr_mhe"
    cfg["smpl_stream"]["enabled"] = True
    cfg["smpl_stream"]["retargeter"] = "smpl_ik_v2"
    cfg["smpl_stream"]["output_shape_mode"] = "neutral_beta"
    src = SyntheticHumanSource(12, fps=30.0)
    vp = V.VisionProcess(src, SyntheticKeypointBackend(src.truth), publisher=None, cfg=cfg)
    for _ in range(12):
        r = vp.step()
        assert r is not None and r.skeleton.covariance_m2 is not None
    vp.close()
    s = vp.summary()
    assert s["retargeter"] == "gmr_mhe"
    assert s["process"]["smpl_stream"]["retargeter"] == "smpl_ik_v2"
    assert s["process"]["smpl_stream"]["output_shape_mode"] == "neutral_beta"
    log = vp.log_arrays()
    assert "covariance_m2" in log and log["covariance_m2"].shape == (12, NUM_KEYPOINTS, 3, 3)
    assert np.any(np.isfinite(log["covariance_m2"]))

    # SMPL-only fast path: skips GMR completely (`retargeter == "none"`), still publishes SmplReference & logs cov
    cfg_only = V.load_vision_config()
    cfg_only["smpl_stream"]["enabled"] = True
    cfg_only["smpl_stream"]["smpl_only"] = True
    cfg_only["smpl_stream"]["retargeter"] = "smpl_ik_v2"
    cfg_only["smpl_stream"]["output_shape_mode"] = "neutral_beta"
    src2 = SyntheticHumanSource(12, fps=30.0)
    vp2 = V.VisionProcess(src2, SyntheticKeypointBackend(src2.truth), publisher=None, cfg=cfg_only)
    assert vp2.smpl_only is True and vp2.retargeter_name == "none"
    for _ in range(12):
        r2 = vp2.step()
        assert r2 is not None and r2.skeleton.covariance_m2 is not None
    vp2.close()
    s2 = vp2.summary()
    assert s2["process"]["smpl_stream"]["smpl_only"] is True
    assert vp2.log_arrays()["smpl_step_ms"].shape == (12,)


def test_launcher_cli_and_benchmark_expose_all_three_routes(monkeypatch, tmp_path):
    from scripts import g1_launcher as gl
    from scripts import g1ctl

    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "running", lambda _n: False)
    monkeypatch.setattr(gl, "_camera_busy_for", lambda _n: None)

    started: list[tuple[str, list[str]]] = []

    def _rec(name, cmd, *, hardware=False):
        started.append((name, list(cmd)))

    # Route 1: gmr_mhe
    ok, _ = gl.dispatch_action("stream_start", {"retargeter": "gmr_mhe"}, start_fn=_rec)
    assert ok and started[-1][1][started[-1][1].index("--retargeter") + 1] == "gmr_mhe"
    assert "--smpl-stream" not in started[-1][1]

    # Route 2: smpl_ik_v2 neutral_beta
    ok, _ = gl.dispatch_action("stream_start", {"smpl_mode": "v2_neutral"}, start_fn=_rec)
    cmd2 = started[-1][1]
    assert ok and "--smpl-stream" in cmd2
    assert cmd2[cmd2.index("--smpl-retargeter") + 1] == "smpl_ik_v2"
    assert cmd2[cmd2.index("--smpl-shape") + 1] == "neutral_beta"

    # Route 3: smpl_ik_v2 fitted_beta
    ok, _ = gl.dispatch_action("stream_start", {"smpl_mode": "v2_fitted"}, start_fn=_rec)
    cmd3 = started[-1][1]
    assert ok and "--smpl-stream" in cmd3
    assert cmd3[cmd3.index("--smpl-retargeter") + 1] == "smpl_ik_v2"
    assert cmd3[cmd3.index("--smpl-shape") + 1] == "fitted_beta"

    # Backward compatibility: plain --smpl stays exact v1 command
    ok, _ = gl.dispatch_action("stream_start", {"smpl_stream": True}, start_fn=_rec)
    cmd_v1 = started[-1][1]
    assert ok and "--smpl-stream" in cmd_v1 and "--smpl-retargeter" not in cmd_v1

    # g1ctl parser accepts new flags cleanly
    ap = g1ctl.build_parser()
    a1 = ap.parse_args(["stream", "--retargeter", "gmr_mhe", "--smpl-mode", "v2_neutral", "--print"])
    assert a1.retargeter == "gmr_mhe" and a1.smpl_mode == "v2_neutral"

    # Benchmark registry exposes all 3 new variants
    from g1_teleop.tools.smpl_sonic_benchmark import VARIANTS
    for vname in ("gmr_mhe_sonic_v11", "smpl_v2_sonic_lowlat_neutral", "smpl_v2_sonic_v11"):
        assert vname in VARIANTS
