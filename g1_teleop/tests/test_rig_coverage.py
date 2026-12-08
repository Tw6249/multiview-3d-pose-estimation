"""camera_rig.coverage on a synthetic rig with known geometry, and projection parity with OpenCV."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g1_teleop.camera_rig.coverage import aim_suggestions, coverage_map, project_points, visible
from g1_teleop.contracts.camera import CameraCalibration, RigCalibration


def _look_at(centre, target):
    centre = np.asarray(centre, float)
    z = np.asarray(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                     # image y points down
    R = np.stack([x, y, z])                # rows: camera axes in world
    return R, -R @ centre


def _bisector_target(centre, feet=0.02, head=1.85):
    """A look-at point whose ray bisects the angle between the feet and head directions of a column at the origin."""
    c = np.asarray(centre, float)
    u = np.array([0.0, 0.0, feet]) - c
    w = np.array([0.0, 0.0, head]) - c
    b = u / np.linalg.norm(u) + w / np.linalg.norm(w)
    return c + b


def _rig(target=(0.0, 0.0, 0.95), radius=3.0, height=2.0, dist=None, bisect=False):
    cams = []
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        centre = (radius * math.cos(a), radius * math.sin(a), height)
        R, t = _look_at(centre, _bisector_target(centre) if bisect else target)
        K = np.array([[400.0, 0.0, 406.0], [0.0, 400.0, 310.0], [0.0, 0.0, 1.0]])
        cams.append(CameraCalibration(f"C{k}", (812, 620), K, np.zeros(5) if dist is None else np.asarray(dist), R, t))
    return RigCalibration(tuple(cams))


def test_full_body_coverage_centre_and_below_a_camera():
    rig = _rig()
    cm = coverage_map(rig, (-6, 6), (-6, 6), 0.1)
    assert cm.count_at(0.0, 0.0) == 4
    assert cm.full_body.max() == 4
    # a person standing right under camera 0 is outside camera 0's view (it looks away, downwards at the centre)
    c0 = rig.cameras[0].centre_w
    i = int(np.argmin(np.abs(cm.ys - c0[1])))
    j = int(np.argmin(np.abs(cm.xs - c0[0])))
    assert not cm.per_camera_full[0, i, j]
    assert cm.area_with_at_least(4) > 1.0
    assert cm.area_with_at_least(3) >= cm.area_with_at_least(4) >= 0.0


def test_aim_suggestion_zero_when_centred_and_positive_when_aimed_high():
    rig = _rig(bisect=True)                      # optical axes bisect the feet / head directions
    for s in aim_suggestions(rig, (0.0, 0.0)):
        assert abs(s.tilt_down_deg) < 0.5 and abs(s.pan_right_deg) < 0.5
        assert s.sees_now and s.fits_after
    high = _rig(target=(0.0, 0.0, 2.6))          # cameras look over the operator's head
    sugg = aim_suggestions(high, (0.0, 0.0))
    assert all(s.tilt_down_deg > 5.0 for s in sugg)
    assert all(s.fits_after for s in sugg)
    assert not any(s.sees_now for s in sugg)     # feet are below the image now


def test_projection_matches_opencv_with_distortion():
    cv2 = pytest.importorskip("cv2")
    dist = np.array([-0.12, 0.07, 0.0002, -0.0001, 0.01])
    cam = _rig(dist=dist).cameras[0]
    rng = np.random.default_rng(0)
    X = rng.uniform([-0.5, -0.5, 0.0], [0.5, 0.5, 1.9], size=(50, 3))
    uv, _ = project_points(cam, X)
    rvec, _ = cv2.Rodrigues(cam.R_w2c)
    ref, _ = cv2.projectPoints(X, rvec, cam.t_w2c, cam.K, dist)
    assert np.allclose(uv, ref.reshape(-1, 2), atol=1e-6)


def test_points_behind_camera_are_not_visible():
    cam = _rig().cameras[0]
    behind = cam.centre_w + (cam.centre_w - np.array([0.0, 0.0, 0.95]))
    assert not visible(cam, behind[None])[0]
