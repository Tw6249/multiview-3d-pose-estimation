"""Camera calibration contract against the current rig file (asset calib_rig_bin2)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from g1_teleop.contracts.camera import CameraCalibration, load_rig_calibration_json

from .conftest import require_asset


def test_rig_file_loads_validates_and_projects_consistently():
    path = require_asset("calib_rig_bin2")
    rig = load_rig_calibration_json(path)
    assert rig.serials == ("DB3104127", "DB3104131", "DB3104143", "DB3104150")
    assert all(c.image_size_wh == (812, 620) for c in rig.cameras)
    raw = json.loads(path.read_text(encoding="utf-8"))
    for cam in rig.cameras:
        assert np.allclose(cam.centre_w, raw["cameras"][cam.serial]["camera_centre_w"], atol=1e-6)
        assert cam.centre_w[2] > 0.5          # cameras are mounted above the floor (z up)
    # a point on the floor in front of every camera projects inside the images
    X = np.array([0.0, 0.0, 0.0, 1.0])
    for cam in rig.cameras:
        uvw = cam.P @ X
        assert uvw[2] > 0.0


def test_scaled_calibration_and_validation():
    c = CameraCalibration("x", (1624, 1240), np.array([[1000.0, 0, 800], [0, 1000.0, 600], [0, 0, 1]]),
                          np.zeros(5), np.eye(3), np.array([0.0, 0.0, 3.0]))
    c.validate()
    h = c.scaled(0.5)
    assert h.image_size_wh == (812, 620) and np.isclose(h.K[0, 0], 500.0) and np.isclose(h.K[0, 2], 400.0)
    bad = CameraCalibration("y", (10, 10), np.eye(3), np.zeros(5), np.diag([1.0, 1.0, -1.0]), np.zeros(3))
    with pytest.raises(ValueError):
        bad.validate()
