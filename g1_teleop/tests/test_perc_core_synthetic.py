"""perception_3d/synthetic.py: synthetic rig geometry, projection (numpy distortion == cv2) and missing-point rules."""
from __future__ import annotations

import numpy as np
import pytest

from g1_teleop.contracts.camera import CameraCalibration, load_rig_calibration_json
from g1_teleop.contracts.keypoints import KP, mirror_points_y
from g1_teleop.perception_3d import synthetic as syn

from .conftest import require_asset


def test_circular_rig_matches_the_real_layout_and_looks_at_the_target():
    rig = syn.circular_rig()
    rig.validate()
    assert len(rig.cameras) == 4 and all(c.image_size_wh == (812, 620) for c in rig.cameras)
    for cam in rig.cameras:
        uv, depth = syn.project_points(np.array([[0.0, 0.0, 0.9]]), cam)
        assert np.allclose(uv[0], [406.0, 310.0], atol=1e-9) and depth[0] > 2.0     # look-at -> principal point
        assert cam.centre_w[2] == pytest.approx(1.3)
        # OpenCV camera frame: image +v (camera +Y) points down in the world
        assert (cam.R_w2c.T @ np.array([0.0, 1.0, 0.0]))[2] < 0.0


def test_pinhole_projection_agrees_with_P():
    rig = syn.circular_rig(n_cams=5, radius_m=3.0)
    X = syn.synthesize_human_27_pose(torso_yaw_rad=0.4)
    uv_p = syn.project_points_pinhole(X, rig.P)
    for i, cam in enumerate(rig.cameras):
        uv, _ = syn.project_points(X, cam, distort=False)
        assert np.allclose(uv, uv_p[i], atol=1e-9)


def test_numpy_distortion_matches_cv2_project_points():
    cv2 = pytest.importorskip("cv2")
    rig = load_rig_calibration_json(require_asset("calib_rig_bin2"))
    rng = np.random.default_rng(11)
    X = np.c_[rng.uniform(-0.8, 0.8, 200), rng.uniform(-0.8, 0.8, 200), rng.uniform(0.0, 1.9, 200)]
    extra = [np.array([-0.11, 0.06, 1e-3, -5e-4, 0.01, 0.002, -0.001, 0.003]),
             np.array([-0.11, 0.06, 1e-3, -5e-4, 0.01, 0.002, -0.001, 0.003, 1e-3, -2e-4, 5e-4, 1e-4])]
    cams = list(rig.cameras) + [CameraCalibration("X%d" % i, (812, 620), rig.cameras[0].K, d, rig.cameras[0].R_w2c,
                                                  rig.cameras[0].t_w2c) for i, d in enumerate(extra)]
    for cam in cams:
        uv, depth = syn.project_points(X, cam)
        rvec = cv2.Rodrigues(cam.R_w2c)[0]
        ref = cv2.projectPoints(X.reshape(-1, 1, 3), rvec, cam.t_w2c, cam.K, cam.dist)[0].reshape(-1, 2)
        assert np.all(depth > 0.0)
        assert np.max(np.abs(uv - ref)) < 1e-6, cam.serial


def test_missing_points_get_zero_confidence_and_nan_pixels():
    rig = syn.circular_rig()
    X = syn.synthesize_human_27_pose()
    X[KP["nose"]] = rig.cameras[0].centre_w + 0.01 * (rig.cameras[0].R_w2c.T @ np.array([0.0, 0.0, -1.0]))  # behind 0
    X[KP["left_eye"]] = [40.0, 0.0, 0.9]                     # far outside every image / behind some cameras
    X[KP["right_eye"]] = np.nan
    k2d = syn.keypoints2d_from_points(X, rig, confidence=0.8)
    k2d.validate()
    assert k2d.uvc[0, KP["nose"], 2] == 0.0 and np.all(np.isnan(k2d.uvc[0, KP["nose"], :2]))
    assert np.all(k2d.uvc[:, KP["left_eye"], 2] == 0.0)
    assert np.all(k2d.uvc[:, KP["right_eye"], 2] == 0.0)
    assert np.all(k2d.uvc[:, KP["left_hip"], 2] == 0.8)
    with pytest.raises(ValueError):
        syn.keypoints2d_from_points(X, rig, noise_px=1.0)     # noise needs a seeded generator
    with pytest.raises(ValueError):
        syn.keypoints2d_from_points(X[:5], rig)


def test_noise_is_seeded_and_has_the_requested_scale():
    rig = syn.circular_rig()
    X = syn.synthesize_human_27_pose()
    clean = syn.keypoints2d_from_points(X, rig)
    a = syn.keypoints2d_from_points(X, rig, noise_px=2.0, rng=np.random.default_rng(3))
    b = syn.keypoints2d_from_points(X, rig, noise_px=2.0, rng=np.random.default_rng(3))
    assert np.array_equal(a.uvc, b.uvc)
    d = (a.uvc - clean.uvc)[..., :2].ravel()
    assert np.std(d) == pytest.approx(2.0, rel=0.15)


def test_synthetic_human_is_left_right_symmetric_with_feet_on_the_floor():
    X = syn.synthesize_human_27_pose()
    assert np.allclose(mirror_points_y(X), X, atol=1e-12)       # default pose is mirror symmetric
    assert X[KP["left_hip"], 1] > 0.0 > X[KP["right_hip"], 1]   # +Y is left
    assert X[KP["nose"], 0] > X[KP["left_ear"], 0]              # +X is forward
    for n in ("left_heel", "right_heel", "left_big_toe", "right_small_toe"):
        # the ported knee solver shortens a fully extended leg by 1e-5 m, so the sole sits 10 um above z = 0
        assert X[KP[n], 2] == pytest.approx(0.0, abs=2e-5)
    lifted = syn.synthesize_human_27_pose(root_z_offset_m=0.3)
    assert np.allclose(lifted[:, 2] - X[:, 2], 0.3)
