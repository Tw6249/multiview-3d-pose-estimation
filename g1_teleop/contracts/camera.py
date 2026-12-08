"""Camera calibration contract (重构方案 §2.2): per-camera pinhole + distortion model and world pose, metres, world W.

Projection of a world point X (3,): x_c = R_w2c X + t_w2c; distorted pixel = OpenCV projectPoints(K, dist) of x_c.
P = K [R_w2c | t_w2c] is the UNDISTORTED projection; 2D keypoints are undistorted (cv2.undistortPoints with P=K)
before any linear triangulation. Image size is the size of the frames the calibration applies to (binning matters:
a calibration for 812x620 (2x2 binning) is not valid for 1624x1240 frames without rescaling K).
The existing rig file (asset calib_rig_bin2) is read as-is: keys serial, image_size_wh, K, dist_coeffs, R_w2c, t_w2c.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CameraCalibration:
    serial: str
    image_size_wh: tuple[int, int]
    K: np.ndarray          # (3, 3)
    dist: np.ndarray       # (k,) OpenCV distortion coefficients (k in 4, 5, 8, 12, 14)
    R_w2c: np.ndarray      # (3, 3) proper rotation
    t_w2c: np.ndarray      # (3,) metres
    reprojection_rmse_px: float = float("nan")

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.hstack([self.R_w2c, self.t_w2c[:, None]])

    @property
    def centre_w(self) -> np.ndarray:
        return -self.R_w2c.T @ self.t_w2c

    def validate(self) -> None:
        if self.K.shape != (3, 3) or self.R_w2c.shape != (3, 3) or self.t_w2c.shape != (3,):
            raise ValueError(f"{self.serial}: bad calibration array shapes")
        if self.dist.ndim != 1 or self.dist.shape[0] not in (4, 5, 8, 12, 14):
            raise ValueError(f"{self.serial}: distortion must have 4/5/8/12/14 coefficients")
        if not np.allclose(self.R_w2c.T @ self.R_w2c, np.eye(3), atol=1e-6) or np.linalg.det(self.R_w2c) < 0.0:
            raise ValueError(f"{self.serial}: R_w2c is not a proper rotation")
        if not (self.K[0, 0] > 0 and self.K[1, 1] > 0):
            raise ValueError(f"{self.serial}: focal lengths must be positive")
        w, h = self.image_size_wh
        if not (w > 0 and h > 0):
            raise ValueError(f"{self.serial}: image size must be positive")

    def scaled(self, factor: float) -> "CameraCalibration":
        """Same camera for images resized by `factor` (e.g. 0.5 for 2x2 binning): K rows 0-1 scaled, pose unchanged."""
        S = np.diag([factor, factor, 1.0])
        w, h = self.image_size_wh
        return CameraCalibration(self.serial, (int(round(w * factor)), int(round(h * factor))), S @ self.K,
                                 self.dist.copy(), self.R_w2c.copy(), self.t_w2c.copy(), self.reprojection_rmse_px)


@dataclass(frozen=True)
class RigCalibration:
    cameras: tuple[CameraCalibration, ...]
    source: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def serials(self) -> tuple[str, ...]:
        return tuple(c.serial for c in self.cameras)

    @property
    def P(self) -> np.ndarray:
        return np.stack([c.P for c in self.cameras])

    @property
    def K(self) -> np.ndarray:
        return np.stack([c.K for c in self.cameras])

    def camera(self, serial: str) -> CameraCalibration:
        for c in self.cameras:
            if c.serial == serial:
                return c
        raise KeyError(serial)

    def subset(self, serials) -> "RigCalibration":
        return RigCalibration(tuple(self.camera(s) for s in serials), self.source, dict(self.metadata))

    def validate(self) -> None:
        if len(self.cameras) < 2:
            raise ValueError("a rig needs at least two cameras")
        if len(set(self.serials)) != len(self.serials):
            raise ValueError("duplicate camera serials")
        for c in self.cameras:
            c.validate()


def load_rig_calibration_json(path: str | Path, serial_order=None) -> RigCalibration:
    """Read the project's rig JSON ({"cameras": {serial: {...}}, ...}). Camera order = sorted serials unless given."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    cams = d["cameras"]
    order = list(serial_order) if serial_order is not None else sorted(cams)
    out = []
    for s in order:
        c = cams[s]
        out.append(CameraCalibration(
            serial=str(c.get("serial", s)), image_size_wh=tuple(int(v) for v in c["image_size_wh"]),
            K=np.array(c["K"], dtype=np.float64), dist=np.array(c["dist_coeffs"], dtype=np.float64).ravel(),
            R_w2c=np.array(c["R_w2c"], dtype=np.float64), t_w2c=np.array(c["t_w2c"], dtype=np.float64).ravel(),
            reprojection_rmse_px=float(c.get("reprojection_rmse_px", float("nan")))))
    meta = {k: v for k, v in d.items() if k != "cameras"}
    rig = RigCalibration(tuple(out), source=str(path), metadata=meta)
    rig.validate()
    for cam in rig.cameras:      # the stored P must agree with K [R | t] (guards against a stale field)
        stored = cams[cam.serial].get("P")
        if stored is not None and not np.allclose(np.array(stored, dtype=np.float64), cam.P, rtol=1e-6, atol=1e-6):
            raise ValueError(f"{cam.serial}: stored P disagrees with K [R | t]")
    return rig
