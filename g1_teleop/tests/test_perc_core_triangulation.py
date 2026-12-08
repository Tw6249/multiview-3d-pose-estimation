"""Ported from tests/test_s2_triangulation.py (git 97c45ce + working tree 2026-11-11). Changes: the 6-camera consensus
accuracy test (120 px outliers) and the continuous residual sweep are kept; the 0.25 m clamp test is replaced by the
reject-only speed-gate tests; the literal two-round xfail is dropped with that code path; new: live-log skeletons in the
synthetic and the real rig (1-3 px), MLE efficiency, single 40 px outlier, < 2 views, 2-view limits, the 2-of-4
negative result (strict xfail), numba / plain-Python / numpy parity.

perception_3d/triangulation.py tests. All inputs are SIMULATED projections of known or recorded skeletons."""
from __future__ import annotations

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.camera import load_rig_calibration_json
from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS
from g1_teleop.contracts.messages import Keypoints2D
from g1_teleop.eval.datasets import iter_live_frame_log
from g1_teleop.perception_3d import triangulation as tr
from g1_teleop.perception_3d.synthetic import circular_rig, keypoints2d_from_points, project_points_pinhole, \
    synthesize_human_27_pose

from .conftest import require_asset


def _real_rig():
    pytest.importorskip("cv2")             # the real rig has lens distortion -> cv2.undistortPointsIter
    return load_rig_calibration_json(require_asset("calib_rig_bin2"))


def _rig(name):
    return circular_rig() if name == "synthetic" else _real_rig()


def _live_skeletons(start=8600, stop=8900, step=3):
    require_asset("live_frames_dqzero")
    return [fr.skeleton.points_m for fr in iter_live_frame_log("live_frames_dqzero", start=start, stop=stop)
            if fr.index % step == 0 and fr.skeleton.valid.all()]


def _k2d(uvc, serials, seq=0, t=0.0):
    return Keypoints2D(seq=seq, t_capture_s=t, uvc=uvc, camera_serials=tuple(serials), backend="test")


@pytest.mark.parametrize("rig_name", ["synthetic", "calib_rig_bin2"])
def test_live_skeletons_with_1_to_3_px_noise_median_error_below_1cm(rig_name):
    rig = _rig(rig_name)
    frames = _live_skeletons()
    assert len(frames) >= 50
    rng = np.random.default_rng(20261111)
    tri = tr.MultiViewTriangulator()
    errs, valid = [], []
    for i, X in enumerate(frames):
        k2d = keypoints2d_from_points(X, rig, confidence=0.9, noise_px=rng.uniform(1.0, 3.0), rng=rng,
                                      t_capture_s=0.1 * i, seq=i)
        r = tri.process(k2d, rig)
        errs.append(np.linalg.norm(r.points_m - X, axis=1))
        valid.append(r.valid)
        assert np.all(r.n_views[r.valid] >= 2) and np.all(np.isfinite(r.reproj_px[r.valid]))
        assert np.all(np.isnan(r.points_m[~r.valid]))
    errs, valid = np.concatenate(errs), np.concatenate(valid)
    assert valid.mean() > 0.99                         # Gaussian noise <= 3 px never looks like a 15 px outlier
    assert np.nanmedian(errs) < 0.01


def _old_six_camera_rig():
    """Geometry of the old S2 test (create_circular_camera_rig defaults): 6 cameras, r = 3.2 m, 1.35 m, 1280x720."""
    return circular_rig(n_cams=6, radius_m=3.2, height_m=1.35, image_size_wh=(1280, 720), focal_px=950.0,
                        first_angle_rad=0.0)


def test_six_camera_consensus_with_120px_outliers_keeps_mpjpe_below_8mm():
    """Port of test_s2_consensus_triangulation_velocity_clamp_and_speed (accuracy part): sigma 2 px plus 1-2 cameras
    per joint moved 120 px with a confident (0.8) score; 100 Hz squat / yaw motion."""
    rig = _old_six_camera_rig()
    rng = np.random.default_rng(20261024)
    tri = tr.MultiViewTriangulator()
    mpjpe = []
    for f in range(120):
        t = f * 0.01
        gt = synthesize_human_27_pose(height_m=1.75, squat_depth_m=0.08 * (0.5 - 0.5 * np.cos(np.pi * t)),
                                      torso_yaw_rad=0.20 * np.sin(2.0 * np.pi * 0.4 * t))
        uvc = keypoints2d_from_points(gt, rig, confidence=0.9, noise_px=2.0, rng=rng, t_capture_s=t, seq=f).uvc.copy()
        for j in range(NUM_KEYPOINTS):
            for c in rng.choice(6, size=int(rng.integers(1, 3)), replace=False):
                a = float(rng.uniform(0.0, 2.0 * np.pi))
                uvc[c, j, 0] += 120.0 * np.cos(a)
                uvc[c, j, 1] += 120.0 * np.sin(a)
                uvc[c, j, 2] = 0.8
        r = tri.process(_k2d(uvc, rig.serials, seq=f, t=t), rig)
        assert r.valid.all() and np.all(r.n_views >= 4)
        mpjpe.append(np.mean(np.linalg.norm(r.points_m - gt, axis=1)))
    assert np.mean(mpjpe) < 0.008


def test_residual_sweep_across_the_inlier_threshold_is_continuous():
    """Port of test_s2_continuous_residual_sweep_and_covariance: one camera's error swept 0..40 px in 0.1 px steps
    across the 15 px inlier threshold moves the point continuously; covariances stay symmetric positive definite.
    The inlier COUNT changes (6 -> 5) at the threshold, the position does not jump."""
    rig = _old_six_camera_rig()
    gt = synthesize_human_27_pose(height_m=1.75)
    base = keypoints2d_from_points(gt, rig, confidence=0.9).uvc
    tri = tr.MultiViewTriangulator()
    j = 20
    traj, counts = [], []
    for err in np.linspace(0.0, 40.0, 401):
        uvc = base.copy()
        uvc[0, j, 0] += float(err)
        r = tri.process(_k2d(uvc, rig.serials), rig, use_history=False)
        cov = r.covariance_m2[j]
        assert np.all(np.isfinite(cov)) and np.allclose(cov, cov.T, atol=1e-10)
        assert float(np.min(np.linalg.eigvalsh(cov))) > 0.0
        traj.append(r.points_m[j].copy())
        counts.append(int(r.n_views[j]))
    steps = np.linalg.norm(np.diff(np.array(traj), axis=0), axis=1)
    assert float(np.max(steps)) < 0.25e-3
    assert counts[0] == 6 and counts[-1] == 5


def test_error_matches_the_reprojection_optimum_at_3px():
    """At 3 px the median error is about 1 cm on this geometry; it equals the nonlinear least-squares optimum, so it
    is the geometry's limit, not an estimator loss."""
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    rig = circular_rig()
    P = rig.P
    frames = _live_skeletons(step=15)
    rng = np.random.default_rng(3)
    tri = tr.MultiViewTriangulator()
    ours, mle = [], []
    for X in frames:
        k2d = keypoints2d_from_points(X, rig, confidence=0.9, noise_px=3.0, rng=rng)
        r = tri.process(k2d, rig, use_history=False)
        for j in range(NUM_KEYPOINTS):
            m = k2d.uvc[:, j, 2] > 0
            obs = k2d.uvc[m, j, :2]

            def res(x):
                return (project_points_pinhole(x[None], P[m])[:, 0] - obs).ravel()

            ours.append(np.linalg.norm(r.points_m[j] - X[j]))
            mle.append(np.linalg.norm(least_squares(res, r.points_m[j], method="lm").x - X[j]))
    assert np.median(ours) <= 1.05 * np.median(mle) + 2e-4


def _place_in_rig_4view_overlap(X: np.ndarray, rig) -> np.ndarray:
    """Shift a 3D skeleton horizontally in XY into a 4-camera overlap spot when the rig's world origin moved
    after recalibration, preserving skeleton shape, height z, and full-body 4-view visibility."""
    if (keypoints2d_from_points(X, rig).uvc[:, :, 2] > 0).sum(axis=0).min() == len(rig.cameras):
        return X
    X0 = X.copy()
    X0[:, :2] -= X0[:, :2].mean(axis=0)
    aims = []
    for c in rig.cameras:
        z_axis = c.R_w2c.T @ np.array([0.0, 0.0, 1.0])
        if abs(float(z_axis[2])) > 1e-6:
            aims.append(c.centre_w + ((0.9 - c.centre_w[2]) / z_axis[2]) * z_axis)
    cx, cy = (np.mean(aims, axis=0)[:2] if aims else np.zeros(2))
    best_X, best_margin = None, -1e9
    for dx in np.linspace(-1.5, 1.5, 31):
        for dy in np.linspace(-1.5, 1.5, 31):
            Xp = X0.copy()
            Xp[:, 0] += cx + dx
            Xp[:, 1] += cy + dy
            uvc = keypoints2d_from_points(Xp, rig).uvc
            if (uvc[:, :, 2] > 0).sum(axis=0).min() == len(rig.cameras):
                margin = min(
                    min(float(uvc[ci, :, 0].min()), float(c.image_size_wh[0] - uvc[ci, :, 0].max()),
                        float(uvc[ci, :, 1].min()), float(c.image_size_wh[1] - uvc[ci, :, 1].max()))
                    for ci, c in enumerate(rig.cameras)
                )
                if margin > best_margin:
                    best_margin = margin
                    best_X = Xp
    assert best_X is not None, "rig has no 4-camera full-body overlap spot in search grid"
    return best_X


@pytest.mark.parametrize("rig_name", ["synthetic", "calib_rig_bin2"])
def test_noise_free_points_are_exact(rig_name):
    rig = _rig(rig_name)
    X = _place_in_rig_4view_overlap(synthesize_human_27_pose(torso_yaw_rad=0.3, root_xy_m=np.array([0.1, -0.2])), rig)
    r = tr.MultiViewTriangulator().process(keypoints2d_from_points(X, rig), rig, use_history=False)
    assert r.valid.all() and np.all(r.n_views == 4)
    assert np.max(np.linalg.norm(r.points_m - X, axis=1)) < 1e-6
    assert np.max(r.reproj_px) < 1e-4
    if rig_name == "synthetic":
        uv = project_points_pinhole(X, rig.P)
        for j in (0, 9, 15, 26):
            assert np.allclose(tr.homogeneous_dlt_numpy(uv[:, j], rig.P), X[j], atol=1e-7)


@pytest.mark.parametrize("rig_name", ["synthetic", "calib_rig_bin2"])
def test_one_view_shifted_40px_is_rejected_from_the_inliers(rig_name):
    rig = _rig(rig_name)
    X = _place_in_rig_4view_overlap(_live_skeletons(step=50)[0], rig)
    rng = np.random.default_rng(10)
    k2d = keypoints2d_from_points(X, rig, confidence=0.9, noise_px=1.0, rng=rng)
    tri = tr.MultiViewTriangulator()
    base = tri.process(k2d, rig, use_history=False)
    assert np.all(base.n_views == 4)
    uvc = k2d.uvc.copy()
    ang = rng.uniform(0.0, 2.0 * np.pi, NUM_KEYPOINTS)
    uvc[2, :, 0] += 40.0 * np.cos(ang)
    uvc[2, :, 1] += 40.0 * np.sin(ang)
    r = tri.process(_k2d(uvc, k2d.camera_serials), rig, use_history=False)
    assert r.valid.all()
    assert np.all(r.n_views == 3)                          # n_views drops: the shifted camera is not an inlier
    assert not r.inlier_mask[2].any() and r.inlier_mask[[0, 1, 3]].all()
    assert np.all(r.n_candidates == 4)
    assert np.median(np.linalg.norm(r.points_m - X, axis=1)) < 0.01
    assert np.max(np.linalg.norm(r.points_m - base.points_m, axis=1)) < 0.03


def test_fewer_than_two_views_or_low_confidence_gives_nan():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    uvc = keypoints2d_from_points(X, rig, confidence=0.9).uvc.copy()
    uvc[1:, KP["left_wrist"], 2] = 0.0                      # one camera left
    uvc[:, KP["right_wrist"], 2] = 0.29                     # below min_confidence 0.30 everywhere
    uvc[2:, KP["nose"], 2] = 0.0                            # exactly two views left -> still triangulated
    r = tr.MultiViewTriangulator().process(_k2d(uvc, rig.serials), rig, use_history=False)
    for name in ("left_wrist", "right_wrist"):
        j = KP[name]
        assert not r.valid[j] and np.all(np.isnan(r.points_m[j])) and r.n_views[j] == 0
        assert np.isnan(r.reproj_px[j]) and r.status[j] == tr.STATUS_FEW_VIEWS
        assert np.all(np.isnan(r.covariance_m2[j])) and not r.inlier_mask[:, j].any()
    j = KP["nose"]
    assert r.valid[j] and r.n_views[j] == 2 and np.linalg.norm(r.points_m[j] - X[j]) < 1e-6
    assert r.status_counts()["few_views"] == 2


def test_two_inconsistent_views_are_rejected_but_epipolar_shifts_are_not_detectable():
    """Two views constrain only the direction across the epipolar line: a 40 px vertical shift (across the roughly
    horizontal epipolar lines of equal-height cameras) is rejected; the same shift along u is not detectable."""
    rig = circular_rig()
    X = synthesize_human_27_pose()
    k = keypoints2d_from_points(X, rig, confidence=0.9).uvc.copy()
    k[2:, :, 2] = 0.0
    across = k.copy()
    across[1, :, 1] += 40.0
    r = tr.MultiViewTriangulator().process(_k2d(across, rig.serials), rig, use_history=False)
    assert not r.valid.any() and np.all(r.status == tr.STATUS_NO_CONSENSUS) and np.all(r.n_views == 0)
    along = k.copy()
    along[1, :, 0] += 40.0
    r = tr.MultiViewTriangulator().process(_k2d(along, rig.serials), rig, use_history=False)
    assert r.valid.mean() > 0.9                            # accepted although wrong: a documented 2-view limit
    assert np.median(np.linalg.norm(r.points_m - X, axis=1)) > 0.03


@pytest.mark.xfail(strict=True, reason=(
    "Negative result (perc_core 2026-11-11): with 2 of 4 views shifted 40 px in random directions the two bad views "
    "are often mutually consistent; ~25 % of joints come out valid with > 3 cm error (max ~0.23 m). A seed-ambiguity "
    "rejection rule was prototyped and dropped: it rejected 45 % of the wrong points but also 25 % of the right "
    "ones. Temporal (speed gate) and body-level (HumanFrameGate) checks are the remaining safeguards."))
def test_two_of_four_corrupted_views_never_yield_a_wrong_valid_point():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    rng = np.random.default_rng(9)
    tri = tr.MultiViewTriangulator()
    wrong = 0
    for _ in range(20):
        uvc = keypoints2d_from_points(X, rig, confidence=0.9, noise_px=1.0, rng=rng).uvc.copy()
        bad = rng.choice(4, 2, replace=False)
        ang = rng.uniform(0.0, 2.0 * np.pi, (2, NUM_KEYPOINTS))
        uvc[bad, :, 0] += 40.0 * np.cos(ang)
        uvc[bad, :, 1] += 40.0 * np.sin(ang)
        r = tri.process(_k2d(uvc, rig.serials), rig, use_history=False)
        wrong += int(np.sum(r.valid & (np.linalg.norm(r.points_m - X, axis=1) > 0.03)))
    assert wrong == 0


def test_speed_gate_rejects_jumps_without_moving_points_and_reacquires():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    tri = tr.MultiViewTriangulator()                       # 7.5 m/s, history 0.15 s
    dt = 1.0 / 60.0
    lw = KP["left_wrist"]
    r0 = tri.process(keypoints2d_from_points(X, rig, t_capture_s=0.0), rig)
    assert r0.valid.all()
    jump = X.copy()
    jump[lw] += [0.5, 0.0, 0.0]                            # 0.5 m in 16.7 ms = 30 m/s
    r1 = tri.process(keypoints2d_from_points(jump, rig, t_capture_s=dt, seq=1), rig)
    assert r1.status[lw] == tr.STATUS_SPEED and not r1.valid[lw] and np.all(np.isnan(r1.points_m[lw]))
    assert r1.n_views[lw] == 0 and r1.valid.sum() == NUM_KEYPOINTS - 1   # the rest is untouched
    r2 = tri.process(keypoints2d_from_points(X, rig, t_capture_s=2 * dt, seq=2), rig)
    assert r2.valid[lw]                                    # back near the last accepted point
    fast_ok = X.copy()
    fast_ok[lw] += [5.0 * dt, 0.0, 0.0]                    # 5 m/s < 7.5 m/s passes
    assert tri.process(keypoints2d_from_points(fast_ok, rig, t_capture_s=3 * dt, seq=3), rig).valid[lw]
    # a persistent offset is re-accepted once 7.5 m/s x (time since the last accepted point) covers it
    d = np.linalg.norm(jump[lw] - fast_ok[lw])
    t = 3 * dt
    for k in range(4, 30):
        t = k * dt
        r = tri.process(keypoints2d_from_points(jump, rig, t_capture_s=t, seq=k), rig)
        if r.valid[lw]:
            break
        assert np.all(np.isnan(r.points_m[lw]))            # rejected frames carry no invented point
    assert r.valid[lw] and np.allclose(r.points_m[lw], jump[lw], atol=1e-6)    # accepted as measured, not clamped
    assert 7.5 * (t - 3 * dt) >= d > 7.5 * (t - 4 * dt)


def test_speed_gate_history_expires_after_max_history_gap():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    c = dict(load_config("perception_3d")["triangulation"])
    c["max_joint_speed_m_s"] = 2.0                         # 0.5 m would need 0.25 s > the 0.15 s history
    tri = tr.MultiViewTriangulator(c)
    lw = KP["left_wrist"]
    tri.process(keypoints2d_from_points(X, rig, t_capture_s=0.0), rig)
    jump = X.copy()
    jump[lw] += [0.0, 0.0, 0.5]
    t_acc = None
    for k in range(1, 30):
        r = tri.process(keypoints2d_from_points(jump, rig, t_capture_s=k / 60.0, seq=k), rig)
        if r.valid[lw]:
            t_acc = k / 60.0
            break
    assert t_acc is not None and 0.15 < t_acc <= 0.15 + 1.0 / 60.0 + 1e-9


def test_speed_gate_can_be_disabled_and_time_must_increase():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    c = dict(load_config("perception_3d")["triangulation"])
    c["max_joint_speed_m_s"] = None
    tri = tr.MultiViewTriangulator(c)
    tri.process(keypoints2d_from_points(X, rig, t_capture_s=0.0), rig)
    r = tri.process(keypoints2d_from_points(X + [1.0, 0.0, 0.0], rig, t_capture_s=0.01), rig)
    assert r.valid.all()
    with pytest.raises(ValueError):
        tri.process(keypoints2d_from_points(X, rig, t_capture_s=0.01), rig)
    tri.reset()
    tri.process(keypoints2d_from_points(X, rig, t_capture_s=0.0), rig)       # after reset the clock may restart
    bad = dict(c)
    bad["min_inlier_views"] = 1
    with pytest.raises(ValueError):
        tr.MultiViewTriangulator(bad)
    typo = dict(c)
    typo["reprojection_px"] = 10.0
    with pytest.raises(ValueError):
        tr.MultiViewTriangulator(typo)


def test_camera_order_follows_the_keypoints_and_unknown_serials_raise():
    rig = circular_rig()
    X = synthesize_human_27_pose(torso_yaw_rad=-0.5)
    order = (rig.serials[2], rig.serials[0], rig.serials[3], rig.serials[1])
    tri = tr.MultiViewTriangulator()
    a = tri.process(keypoints2d_from_points(X, rig), rig, use_history=False)
    b = tri.process(keypoints2d_from_points(X, rig, serials=order), rig, use_history=False)
    assert np.allclose(a.points_m, b.points_m, atol=1e-9)
    assert np.array_equal(b.inlier_mask, a.inlier_mask[[2, 0, 3, 1]])
    sub = tri.process(keypoints2d_from_points(X, rig, serials=order[:3]), rig, use_history=False)
    assert np.all(sub.n_views == 3) and np.allclose(sub.points_m, X, atol=1e-6)
    k = keypoints2d_from_points(X, rig)
    with pytest.raises(ValueError):
        tri.process(_k2d(k.uvc, ("nope",) + k.camera_serials[1:]), rig, use_history=False)


def test_covariance_is_symmetric_positive_and_reflects_geometry():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    rng = np.random.default_rng(4)
    k = keypoints2d_from_points(X, rig, confidence=0.9, noise_px=1.0, rng=rng).uvc.copy()
    two = k.copy()
    two[2:, KP["left_knee"], 2] = 0.0
    r4 = tr.MultiViewTriangulator().process(_k2d(k, rig.serials), rig, use_history=False)
    r2 = tr.MultiViewTriangulator().process(_k2d(two, rig.serials), rig, use_history=False)
    for r in (r4, r2):
        c = r.covariance_m2[r.valid]
        assert np.allclose(c, np.swapaxes(c, 1, 2), atol=1e-12)
        assert np.all(np.linalg.eigvalsh(c) > 0.0)
    j = KP["left_knee"]
    assert np.trace(r2.covariance_m2[j]) > 1.5 * np.trace(r4.covariance_m2[j])


def test_seed_dlt_matches_a_plain_numpy_dlt_on_random_inputs():
    rng = np.random.default_rng(12)
    for trial in range(200):
        n = int(rng.integers(2, 6))
        rig = circular_rig(n_cams=max(n, 2), radius_m=float(rng.uniform(1.5, 4.0)), height_m=float(rng.uniform(0.5, 2.5)),
                           focal_px=float(rng.uniform(400, 1200)), first_angle_rad=float(rng.uniform(0, 6.28)))
        X = rng.uniform([-0.5, -0.5, 0.0], [0.5, 0.5, 1.8], size=(1, 3))
        uv = project_points_pinhole(X, rig.P)[:, 0] + rng.normal(0.0, 2.0, size=(n, 2))
        conf = rng.uniform(0.3, 1.0, n)
        uvc_j = np.c_[uv, conf]
        cams = rng.permutation(n).astype(np.int64)
        m = int(rng.integers(2, n + 1))
        x, y, z, ok = tr._solve_dlt_3x3(uvc_j, rig.P, cams, m)
        ref = tr.weighted_dlt_numpy(uv[cams[:m]], conf[cams[:m]], rig.P[cams[:m]])
        assert ok and np.allclose([x, y, z], ref, rtol=1e-7, atol=1e-8), trial


def test_compiled_kernel_matches_the_plain_python_kernel():
    if not tr.HAVE_NUMBA:
        pytest.skip("numba not installed: the plain-Python kernel is the only implementation in this runtime")
    rng = np.random.default_rng(13)
    rig = circular_rig(n_cams=5)
    for trial in range(10):
        X = synthesize_human_27_pose(torso_yaw_rad=float(rng.uniform(-1, 1)))
        uvc = keypoints2d_from_points(X, rig, confidence=rng.uniform(0.1, 1.0, (5, 27)), noise_px=2.0, rng=rng).uvc
        uvc = uvc.copy()
        out = rng.random((5, 27)) < 0.2
        uvc[out, 0] += rng.normal(0.0, 60.0, out.sum())
        uvc[rng.random((5, 27)) < 0.1, 2] = 0.0
        a = tr.triangulate_kernel(uvc, rig.P, 0.3, 15.0, 2)
        b = tr.triangulate_kernel.py_func(uvc, rig.P, 0.3, 15.0, 2)
        for x, y in zip(a, b):
            if x.dtype.kind == "f":
                assert np.allclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True)
            else:
                assert np.array_equal(x, y)


def test_non_finite_pixels_are_never_candidates_even_with_confidence():
    """Guards the fast-math choice: with 'nnan' / 'ninf' LLVM may fold isfinite() away and NaN pixels carrying a
    confidence would enter the solve. (Such input violates the Keypoints2D contract; the kernel must still be safe.)"""
    rig = circular_rig()
    X = synthesize_human_27_pose()
    uvc = keypoints2d_from_points(X, rig, confidence=0.9).uvc.copy()
    a, b = KP["left_knee"], KP["right_knee"]
    uvc[[0, 1], a, 0] = np.nan                          # two of four views non-finite, confidence kept at 0.9
    uvc[[0, 1, 2], b, 1] = np.inf
    for kern in (tr.triangulate_kernel, tr.triangulate_kernel.py_func):
        pts, cov, rep, nv, ncand, inl, status = kern(uvc, rig.P, 0.3, 15.0, 2)
        assert ncand[a] == 2 and status[a] == tr.STATUS_OK and nv[a] == 2
        assert np.linalg.norm(pts[a] - X[a]) < 1e-6
        assert ncand[b] == 1 and status[b] == tr.STATUS_FEW_VIEWS and np.all(np.isnan(pts[b]))


def test_kernel_time_is_small():
    """Indicative only (shared machine); loose bound against accidental O(n^2) regressions or lost compilation."""
    if not tr.HAVE_NUMBA:
        pytest.skip("timing is only meaningful for the compiled kernel")
    import time
    rig = circular_rig()
    X = synthesize_human_27_pose()
    tri = tr.MultiViewTriangulator()
    rng = np.random.default_rng(1)
    ts = []
    for i in range(200):
        k2d = keypoints2d_from_points(X, rig, noise_px=2.0, rng=rng, t_capture_s=i / 60.0, seq=i)
        t0 = time.perf_counter()
        tri.process(k2d, rig)
        ts.append(time.perf_counter() - t0)
    assert np.median(ts) < 2e-3
