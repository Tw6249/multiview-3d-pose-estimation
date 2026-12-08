"""Capture-volume coverage of a calibrated rig and per-camera re-aim suggestions (重构方案 §2.1: the whole body, feet to
head, must be fully visible in >= 3 cameras everywhere in the operator area).

Input : contracts.camera RigCalibration (K, OpenCV 5-coefficient radtan distortion, R_w2c, t_w2c, image size); a floor
        grid (x, y in metres, world W, floor z = 0); body test heights (default feet 0.02 m, pelvis 0.9 m, head 1.85 m);
        an image margin in pixels.
Output: CoverageMap with, per grid cell, the number of cameras that see each height and the number that see the WHOLE
        column (all heights inside the image, in front of the camera); area statistics; AimSuggestion per camera: the tilt
        (about the camera x axis, + = aim lower) and pan (about the camera y axis, + = aim right in the image) that centre
        a body column standing at a target point, and whether feet and head then fit inside the image.
Method: pinhole + radtan distortion projection in numpy (same model as cv2.projectPoints for 5 coefficients); visibility
        = in front of the camera and inside [margin, size - margin]. Occlusion by the operator's own body or by objects is
        NOT modelled, so the counts are an upper bound on what the detector can use.
Failure: ValueError for an empty grid or invalid heights. Pure numpy; no camera access.
Verified by: g1_teleop/tests/test_rig_coverage.py (synthetic rig with known geometry; projection vs cv2 when available).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..contracts.camera import CameraCalibration, RigCalibration

DEFAULT_HEIGHTS_M = (0.02, 0.9, 1.85)


def project_points(cam: CameraCalibration, X_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N,3) world points -> ((N,2) distorted pixels, (N,) camera-frame depth). Pixels are NaN behind the camera."""
    X = np.asarray(X_w, dtype=np.float64).reshape(-1, 3)
    Xc = X @ cam.R_w2c.T + cam.t_w2c
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = Xc[:, 0] / z
        y = Xc[:, 1] / z
    d = np.zeros(5)
    d[: min(5, cam.dist.shape[0])] = cam.dist[:5]
    k1, k2, p1, p2, k3 = d
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    K = cam.K
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    uv = np.stack([u, v], axis=1)
    uv[z <= 0.0] = np.nan
    return uv, z


def visible(cam: CameraCalibration, X_w: np.ndarray, margin_px: float = 10.0) -> np.ndarray:
    uv, z = project_points(cam, X_w)
    w, h = cam.image_size_wh
    with np.errstate(invalid="ignore"):
        inside = ((uv[:, 0] >= margin_px) & (uv[:, 0] <= w - 1 - margin_px)
                  & (uv[:, 1] >= margin_px) & (uv[:, 1] <= h - 1 - margin_px))
    return (z > 0.05) & inside


@dataclass
class CoverageMap:
    xs: np.ndarray                 # (nx,) grid x (m)
    ys: np.ndarray                 # (ny,) grid y (m)
    heights_m: tuple[float, ...]
    per_height: np.ndarray         # (n_heights, ny, nx) number of cameras seeing that height
    full_body: np.ndarray          # (ny, nx) number of cameras seeing ALL heights at that cell
    per_camera_full: np.ndarray    # (n_cams, ny, nx) bool, camera sees the whole column
    serials: tuple[str, ...]
    cell_area_m2: float

    def area_with_at_least(self, n: int) -> float:
        return float(np.count_nonzero(self.full_body >= n) * self.cell_area_m2)

    def count_at(self, x: float, y: float) -> int:
        i = int(np.argmin(np.abs(self.ys - y)))
        j = int(np.argmin(np.abs(self.xs - x)))
        return int(self.full_body[i, j])


def coverage_map(rig: RigCalibration, x_range=(-3.0, 3.0), y_range=(-3.0, 3.0), step_m: float = 0.05,
                 heights_m=DEFAULT_HEIGHTS_M, margin_px: float = 10.0) -> CoverageMap:
    if step_m <= 0.0 or x_range[1] <= x_range[0] or y_range[1] <= y_range[0]:
        raise ValueError("empty grid")
    heights = tuple(float(h) for h in heights_m)
    if not heights or any(not math.isfinite(h) for h in heights):
        raise ValueError("heights must be finite")
    xs = np.arange(x_range[0], x_range[1] + 1e-9, step_m)
    ys = np.arange(y_range[0], y_range[1] + 1e-9, step_m)
    gx, gy = np.meshgrid(xs, ys)
    n_cams = len(rig.cameras)
    per_cam_h = np.zeros((n_cams, len(heights), ys.size, xs.size), dtype=bool)
    for c, cam in enumerate(rig.cameras):
        for k, hz in enumerate(heights):
            pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, hz)], axis=1)
            per_cam_h[c, k] = visible(cam, pts, margin_px).reshape(gx.shape)
    per_camera_full = per_cam_h.all(axis=1)
    return CoverageMap(xs=xs, ys=ys, heights_m=heights, per_height=per_cam_h.sum(axis=0),
                       full_body=per_camera_full.sum(axis=0), per_camera_full=per_camera_full,
                       serials=rig.serials, cell_area_m2=step_m * step_m)


@dataclass
class AimSuggestion:
    serial: str
    tilt_down_deg: float      # rotate the camera about its x axis by this much (+ = aim lower) to centre the column
    pan_right_deg: float      # rotate about its y axis (+ = image content moves left, i.e. the camera aims right)
    span_deg: float           # vertical angular size of the column seen from this camera
    vfov_deg: float
    fits_after: bool          # whole column inside the image (with margin) after applying the rotation
    sees_now: bool            # whole column inside the image now
    feet_v_now_px: float      # image row of the feet now (NaN if behind)
    head_v_now_px: float


def look_at_rotation(centre_w: np.ndarray, target_w: np.ndarray) -> np.ndarray:
    """R_w2c of a zero-roll camera at centre_w whose optical axis passes through target_w (OpenCV axes)."""
    c = np.asarray(centre_w, dtype=np.float64)
    z = np.asarray(target_w, dtype=np.float64) - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("camera looking straight up or down has no defined roll")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def reaimed_rig(rig: RigCalibration, target_xy=(0.0, 0.0), height_m: float | None = None,
                heights_m=DEFAULT_HEIGHTS_M) -> RigCalibration:
    """What-if rig: same camera xy and intrinsics, optional new mounting height, each camera re-aimed (zero roll) so its
    optical axis bisects the feet / head directions of a column at target_xy. Geometry only (no occlusion, no lens or
    mount constraints); for planning a physical change, never as a calibration."""
    lo, hi = min(heights_m), max(heights_m)
    cams = []
    for cam in rig.cameras:
        c = cam.centre_w.copy()
        if height_m is not None:
            c[2] = float(height_m)
        u = np.array([target_xy[0], target_xy[1], lo]) - c
        w = np.array([target_xy[0], target_xy[1], hi]) - c
        R = look_at_rotation(c, c + u / np.linalg.norm(u) + w / np.linalg.norm(w))
        cams.append(CameraCalibration(cam.serial, cam.image_size_wh, cam.K, cam.dist, R, -R @ c,
                                      cam.reprojection_rmse_px))
    return RigCalibration(tuple(cams), source=f"what-if re-aim of {rig.source}", metadata={"height_m": height_m})


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def aim_suggestions(rig: RigCalibration, target_xy=(0.0, 0.0), heights_m=DEFAULT_HEIGHTS_M,
                    margin_px: float = 10.0) -> list[AimSuggestion]:
    """Rotation (camera position fixed) that centres a body column standing at target_xy in each image.

    Uses the undistorted pinhole angles for the rotation and re-checks the fit with the full distorted projection.
    A physical re-aim also moves the lens slightly; re-calibrate after any change (the old extrinsics are void).
    """
    lo, hi = min(heights_m), max(heights_m)
    column = np.array([[target_xy[0], target_xy[1], h] for h in (lo, 0.5 * (lo + hi), hi)])
    out = []
    for cam in rig.cameras:
        Xc = column @ cam.R_w2c.T + cam.t_w2c
        w, h = cam.image_size_wh
        vfov = 2.0 * math.degrees(math.atan(0.5 * h / cam.K[1, 1]))
        uv_now, _ = project_points(cam, column)
        sees_now = bool(visible(cam, column, margin_px).all())
        # pinhole angles: below the optical axis = +, right of it = +
        pitch = np.degrees(np.arctan2(Xc[:, 1], Xc[:, 2]))
        yaw = np.degrees(np.arctan2(Xc[:, 0], Xc[:, 2]))
        tilt = 0.5 * (pitch[0] + pitch[-1])
        pan = float(yaw[1])
        span = float(abs(pitch[0] - pitch[-1]))
        # rotate the camera: new camera frame = R_extra @ old camera frame (aim lower = rotate content up = -x rotation)
        R_extra = _rot_y(-math.radians(pan)) @ _rot_x(math.radians(tilt))
        moved = CameraCalibration(cam.serial, cam.image_size_wh, cam.K, cam.dist, R_extra @ cam.R_w2c,
                                  R_extra @ cam.t_w2c)
        fits = bool(visible(moved, column, margin_px).all())
        out.append(AimSuggestion(serial=cam.serial, tilt_down_deg=float(tilt), pan_right_deg=pan, span_deg=span,
                                 vfov_deg=vfov, fits_after=fits, sees_now=sees_now,
                                 feet_v_now_px=float(uv_now[0, 1]), head_v_now_px=float(uv_now[-1, 1])))
    return out
