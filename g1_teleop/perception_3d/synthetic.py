"""Ported from g1_imitation/core/s2_triangulation.py and g1_imitation/core/synthetic_human.py (git 97c45ce + working
tree 2026-11-11). Changes: covers create_circular_camera_rig / project_points_3d_to_2d (s2_triangulation.py) and
synthesize_human_27_pose (synthetic_human.py); the rig is returned as a contracts.camera RigCalibration (serials, image
size, optional distortion) instead of raw P matrices;
default geometry follows the real four-corner rig (812x620 2x2 binning, f ~ 690 px, cameras at the corners ~1.3 m high)
instead of six cameras at 1280x720; projection applies the OpenCV radial-tangential(-prism) distortion model in numpy
(no cv2 needed) and marks points behind a camera or outside its image as missing (confidence 0, u = v = NaN); the
human pose generator is unchanged apart from using the contracts keypoint layout.

Synthetic cameras, projections and human poses for TESTS AND OFFLINE EXPERIMENTS ONLY. Nothing here is a perception
result; a skeleton made or projected here must never enter the live data path as if it had been measured (AGENTS.md).

circular_rig(...) -> RigCalibration
    n cameras on a circle around `lookat_m`, all looking at it, OpenCV camera frame (+Z optical axis, +X right,
    +Y down). World W: +X forward, +Y left, +Z up, metres. Distortion coefficients optional (default zero).
project_points(points_m, cam, distort=True) -> (uv (J, 2) px, depth (J,) m)
    World points (J, 3) m -> ORIGINAL (distorted) pixel coordinates of `cam` and camera-frame depth. Non-finite
    points give NaN. OpenCV model (cv2.projectPoints) for 4 / 5 / 8 / 12 coefficients; 14 (tilted sensor) raises
    NotImplementedError unless the two tilt terms are zero; a non-zero skew K[0, 1] raises ValueError (cv2 ignores it).
keypoints2d_from_points(points_m, rig, ...) -> contracts Keypoints2D
    Golden-27 points -> per-camera [u, v, c] in rig order (or `serials` order), optional isotropic Gaussian pixel noise
    (px, seeded generator), confidence scalar or (N, 27). A point behind the camera (depth < min_depth_m), outside
    the image (beyond `margin_px`) or non-finite gets confidence 0 and NaN pixels (missing, as the contract allows).
synthesize_human_27_pose(...) -> (27, 3)
    Kinematically consistent standing / squatting / reaching skeleton, feet on z = 0 (unless root_z_offset_m).
Failure behaviour: bad shapes raise ValueError; nothing is silently clipped.
Verified by g1_teleop/tests/test_perc_core_synthetic.py (numpy projection == cv2.projectPoints on the real rig,
pinhole consistency with P = K [R | t], missing-point rules).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts.camera import CameraCalibration, RigCalibration
from ..contracts.keypoints import KP, NUM_KEYPOINTS
from ..contracts.messages import Keypoints2D


# ---- cameras --------------------------------------------------------------------------------------------------------
def look_at_rotation_w2c(cam_pos_w: np.ndarray, lookat_w: np.ndarray, world_up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """R_w2c of an OpenCV camera at `cam_pos_w` looking at `lookat_w` (+Z forward, +X right, +Y down)."""
    z_cam = np.asarray(lookat_w, np.float64) - np.asarray(cam_pos_w, np.float64)
    n = float(np.linalg.norm(z_cam))
    if n < 1e-9:
        raise ValueError("camera position coincides with the look-at point")
    z_cam /= n
    x_cam = np.cross(z_cam, np.asarray(world_up, np.float64))
    nx = float(np.linalg.norm(x_cam))
    if nx < 1e-9:
        raise ValueError("optical axis is parallel to world up; choose another look-at point")
    x_cam /= nx
    y_cam = np.cross(z_cam, x_cam)
    return np.vstack((x_cam, y_cam, z_cam))


def circular_rig(n_cams: int = 4, *, radius_m: float = 2.6, height_m: float = 1.3,
                 lookat_m: tuple[float, float, float] = (0.0, 0.0, 0.9), image_size_wh: tuple[int, int] = (812, 620),
                 focal_px: float = 690.0, dist: np.ndarray | None = None, first_angle_rad: float = math.pi / 4.0,
                 serial_prefix: str = "SYN") -> RigCalibration:
    """Synthetic calibrated rig; defaults mimic the real four-corner rig (calib_rig_bin2) geometry."""
    if n_cams < 2:
        raise ValueError("a rig needs at least two cameras")
    w, h = int(image_size_wh[0]), int(image_size_wh[1])
    K = np.array([[focal_px, 0.0, 0.5 * w], [0.0, focal_px, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64).ravel()
    lookat = np.asarray(lookat_m, dtype=np.float64)
    cams = []
    for k in range(n_cams):
        theta = first_angle_rad + 2.0 * math.pi * k / n_cams
        pos = np.array([lookat[0] + radius_m * math.cos(theta), lookat[1] + radius_m * math.sin(theta), height_m])
        R = look_at_rotation_w2c(pos, lookat)
        cams.append(CameraCalibration(serial=f"{serial_prefix}{k:02d}", image_size_wh=(w, h), K=K.copy(), dist=d.copy(),
                                      R_w2c=R, t_w2c=-R @ pos, reprojection_rmse_px=0.0))
    rig = RigCalibration(tuple(cams), source="synthetic:circular_rig",
                         metadata={"radius_m": radius_m, "height_m": height_m, "lookat_m": list(lookat)})
    rig.validate()
    return rig


# ---- projection -----------------------------------------------------------------------------------------------------
def distort_normalized(xy: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """OpenCV distortion of normalised image coordinates (J, 2) (x/z, y/z) -> distorted normalised (J, 2)."""
    d = np.zeros(14)
    dist = np.asarray(dist, dtype=np.float64).ravel()
    if dist.shape[0] not in (4, 5, 8, 12, 14):
        raise ValueError(f"distortion must have 4/5/8/12/14 coefficients, got {dist.shape[0]}")
    d[: dist.shape[0]] = dist
    if abs(d[12]) > 0.0 or abs(d[13]) > 0.0:
        raise NotImplementedError("tilted-sensor distortion terms (tau_x, tau_y) are not implemented")
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = d[:12]
    x = xy[:, 0]
    y = xy[:, 1]
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6)
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) + s1 * r2 + s2 * r4
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y + s3 * r2 + s4 * r4
    return np.stack([xd, yd], axis=1)


def project_points(points_m: np.ndarray, cam: CameraCalibration, *, distort: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """World points (J, 3) m -> (uv (J, 2) original-image pixels, depth (J,) m along the optical axis)."""
    X = np.asarray(points_m, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError(f"points must be (J, 3), got {X.shape}")
    if abs(float(cam.K[0, 1])) > 0.0:
        raise ValueError("non-zero skew K[0, 1] is not supported (OpenCV ignores it)")
    xc = X @ cam.R_w2c.T + cam.t_w2c
    depth = xc[:, 2].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = xc[:, :2] / xc[:, 2:3]
    if distort:
        xy = distort_normalized(xy, cam.dist)
    uv = np.empty_like(xy)
    uv[:, 0] = cam.K[0, 0] * xy[:, 0] + cam.K[0, 2]
    uv[:, 1] = cam.K[1, 1] * xy[:, 1] + cam.K[1, 2]
    bad = ~np.all(np.isfinite(X), axis=1)
    uv[bad] = np.nan
    depth[bad] = np.nan
    return uv, depth


def project_points_pinhole(points_m: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Undistorted projection with P (N, 3, 4) of (J, 3) points -> (N, J, 2) px (NaN where depth <= 0)."""
    X = np.asarray(points_m, dtype=np.float64)
    Ps = np.asarray(P, dtype=np.float64)
    Xh = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    uvw = np.einsum("nij,pj->npi", Ps, Xh)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[..., :2] / uvw[..., 2:3]
    uv[uvw[..., 2] <= 0.0] = np.nan
    return uv


def keypoints2d_from_points(points_m: np.ndarray, rig: RigCalibration, *, serials=None, confidence=0.9,
                            noise_px: float = 0.0, rng: np.random.Generator | None = None, seq: int = 0,
                            t_capture_s: float = 0.0, backend: str = "synthetic", distort: bool = True,
                            margin_px: float = 0.0, min_depth_m: float = 0.05) -> Keypoints2D:
    """Synthetic Keypoints2D of golden-27 world points as seen by `rig` (see module docstring)."""
    X = np.asarray(points_m, dtype=np.float64)
    if X.shape != (NUM_KEYPOINTS, 3):
        raise ValueError(f"points must be (27, 3), got {X.shape}")
    order = tuple(rig.serials if serials is None else serials)
    n = len(order)
    conf = np.broadcast_to(np.asarray(confidence, dtype=np.float64), (n, NUM_KEYPOINTS)).copy()
    if np.any(~np.isfinite(conf)) or np.any(conf < 0.0) or np.any(conf > 1.0):
        raise ValueError("confidence must be in [0, 1]")
    if noise_px > 0.0 and rng is None:
        raise ValueError("pass a seeded numpy Generator when noise_px > 0 (reproducible tests)")
    uvc = np.zeros((n, NUM_KEYPOINTS, 3), dtype=np.float64)
    for i, s in enumerate(order):
        cam = rig.camera(s)
        uv, depth = project_points(X, cam, distort=distort)
        if noise_px > 0.0:
            uv = uv + rng.normal(0.0, noise_px, size=uv.shape)
        w, h = cam.image_size_wh
        inside = (np.isfinite(depth) & (depth >= min_depth_m) & np.all(np.isfinite(uv), axis=1)
                  & (uv[:, 0] >= -margin_px) & (uv[:, 0] <= w - 1 + margin_px)
                  & (uv[:, 1] >= -margin_px) & (uv[:, 1] <= h - 1 + margin_px))
        uvc[i, :, :2] = np.where(inside[:, None], uv, np.nan)
        uvc[i, :, 2] = np.where(inside, conf[i], 0.0)
    k2d = Keypoints2D(seq=int(seq), t_capture_s=float(t_capture_s), uvc=uvc, camera_serials=order, backend=backend)
    k2d.validate()
    return k2d


# ---- human poses ----------------------------------------------------------------------------------------------------
def _safe_normalize(vec, fallback) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        return np.asarray(fallback, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        fb = np.asarray(fallback, dtype=np.float64)
        return fb / float(np.linalg.norm(fb))
    return v / n


def synthesize_human_27_pose(height_m: float = 1.75, squat_depth_m: float = 0.0, torso_pitch_rad: float = 0.0,
                             torso_yaw_rad: float = 0.0, torso_roll_rad: float = 0.0,
                             l_arm_dir: np.ndarray | None = None, r_arm_dir: np.ndarray | None = None,
                             l_forearm_dir: np.ndarray | None = None, r_forearm_dir: np.ndarray | None = None,
                             l_foot_offset_m: np.ndarray | None = None, r_foot_offset_m: np.ndarray | None = None,
                             root_xy_m: np.ndarray | None = None, single_leg_raise_side: str | None = None,
                             t_pose: bool = False, root_z_offset_m: float = 0.0) -> np.ndarray:
    """Physically consistent golden-27 skeleton (W, metres; feet on z = 0 unless `root_z_offset_m` lifts it rigidly)."""
    scale = height_m / 1.75
    w_hip = 0.105 * scale
    l_thigh = 0.43 * scale
    l_calf = 0.42 * scale
    h_ankle = 0.04 * scale
    l_spine = 0.48 * scale
    w_shldr = 0.18 * scale
    l_uarm = 0.29 * scale
    l_farm = 0.26 * scale

    xy = np.zeros(2) if root_xy_m is None else np.asarray(root_xy_m, dtype=np.float64)
    leg_total = l_thigh + l_calf
    squat = float(np.clip(squat_depth_m, 0.0, 0.55 * leg_total))
    p_pelvis = np.array([xy[0], xy[1], h_ankle + leg_total - squat])
    R_yaw = Rotation.from_euler("z", torso_yaw_rad).as_matrix()
    R_torso = Rotation.from_euler("zyx", [torso_yaw_rad, torso_pitch_rad, torso_roll_rad]).as_matrix()

    p_l_hip = p_pelvis + R_yaw @ np.array([0.0, w_hip, 0.0])
    p_r_hip = p_pelvis + R_yaw @ np.array([0.0, -w_hip, 0.0])
    l_off = np.zeros(3) if l_foot_offset_m is None else np.asarray(l_foot_offset_m, dtype=np.float64)
    r_off = np.zeros(3) if r_foot_offset_m is None else np.asarray(r_foot_offset_m, dtype=np.float64)
    p_l_ankle = np.array([xy[0], xy[1], h_ankle]) + R_yaw @ (np.array([0.0, w_hip, 0.0]) + l_off)
    p_r_ankle = np.array([xy[0], xy[1], h_ankle]) + R_yaw @ (np.array([0.0, -w_hip, 0.0]) + r_off)
    if single_leg_raise_side == "left":
        p_l_ankle = p_l_hip + R_yaw @ np.array([0.22 * scale, 0.02 * scale, -0.55 * leg_total])
    elif single_leg_raise_side == "right":
        p_r_ankle = p_r_hip + R_yaw @ np.array([0.22 * scale, -0.02 * scale, -0.55 * leg_total])

    def solve_knee(p_hip: np.ndarray, p_ankle: np.ndarray) -> np.ndarray:
        vec = p_ankle - p_hip
        dd = float(np.linalg.norm(vec))
        max_d = l_thigh + l_calf - 1e-5
        if dd >= max_d:
            p_ankle[:] = p_hip + max_d * vec / max(dd, 1e-8)
            dd = max_d
        dd = max(dd, abs(l_thigh - l_calf) + 1e-5)
        u = (p_ankle - p_hip) / dd
        cos_a = float(np.clip((l_thigh ** 2 + dd ** 2 - l_calf ** 2) / (2.0 * l_thigh * dd), -1.0, 1.0))
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a ** 2))
        fwd = R_yaw[:, 0]
        bend = fwd - np.dot(fwd, u) * u
        nb = float(np.linalg.norm(bend))
        bend = R_yaw[:, 2] if nb < 1e-6 else bend / nb
        return p_hip + l_thigh * (cos_a * u + sin_a * bend)

    p_l_knee = solve_knee(p_l_hip, p_l_ankle)
    p_r_knee = solve_knee(p_r_hip, p_r_ankle)

    p_neck = p_pelvis + R_torso @ np.array([0.0, 0.0, l_spine])
    p_l_sh = p_neck + R_torso @ np.array([0.0, w_shldr, 0.0])
    p_r_sh = p_neck + R_torso @ np.array([0.0, -w_shldr, 0.0])
    p_nose = p_neck + R_torso @ np.array([0.08 * scale, 0.0, 0.18 * scale])
    p_l_eye = p_nose + R_torso @ np.array([-0.02 * scale, 0.03 * scale, 0.03 * scale])
    p_r_eye = p_nose + R_torso @ np.array([-0.02 * scale, -0.03 * scale, 0.03 * scale])
    p_l_ear = p_nose + R_torso @ np.array([-0.07 * scale, 0.07 * scale, 0.01 * scale])
    p_r_ear = p_nose + R_torso @ np.array([-0.07 * scale, -0.07 * scale, 0.01 * scale])

    if t_pose:
        u_l_u = u_l_f = R_torso @ np.array([0.0, 1.0, 0.0])
        u_r_u = u_r_f = R_torso @ np.array([0.0, -1.0, 0.0])
    else:
        down, fwd = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
        u_l_u = R_torso @ _safe_normalize(np.array([0.05, 0.15, -0.98]) if l_arm_dir is None else l_arm_dir, down)
        u_r_u = R_torso @ _safe_normalize(np.array([0.05, -0.15, -0.98]) if r_arm_dir is None else r_arm_dir, down)
        u_l_f = R_torso @ _safe_normalize(np.array([0.85, 0.0, -0.52]) if l_forearm_dir is None else l_forearm_dir, fwd)
        u_r_f = R_torso @ _safe_normalize(np.array([0.85, 0.0, -0.52]) if r_forearm_dir is None else r_forearm_dir, fwd)
    p_l_el = p_l_sh + l_uarm * u_l_u
    p_r_el = p_r_sh + l_uarm * u_r_u
    p_l_wr = p_l_el + l_farm * u_l_f
    p_r_wr = p_r_el + l_farm * u_r_f

    def make_foot(p_ank: np.ndarray, is_left: bool):
        g = np.array([p_ank[0], p_ank[1], p_ank[2] - h_ankle])
        heel = g + R_yaw @ np.array([-0.05 * scale, 0.0, 0.0])
        side = -1.0 if is_left else 1.0              # big toe is medial: -Y for the left foot, +Y for the right
        btoe = g + R_yaw @ np.array([0.13 * scale, side * 0.03 * scale, 0.0])
        stoe = g + R_yaw @ np.array([0.13 * scale, -side * 0.03 * scale, 0.0])
        return btoe, stoe, heel

    def make_hand(p_wr: np.ndarray, u_fore: np.ndarray, is_left: bool):
        lat = np.cross(R_torso[:, 2], u_fore)
        lat = R_torso[:, 1] if np.linalg.norm(lat) < 1e-5 else lat / float(np.linalg.norm(lat))
        sgn = 1.0 if is_left else -1.0               # left hand: pinky -> index along +lat
        imcp = p_wr + 0.08 * scale * u_fore + sgn * 0.025 * scale * lat
        pmcp = p_wr + 0.08 * scale * u_fore - sgn * 0.025 * scale * lat
        return imcp, pmcp

    l_bt, l_st, l_he = make_foot(p_l_ankle, True)
    r_bt, r_st, r_he = make_foot(p_r_ankle, False)
    l_im, l_pm = make_hand(p_l_wr, u_l_f, True)
    r_im, r_pm = make_hand(p_r_wr, u_r_f, False)
    named = {
        "nose": p_nose, "left_eye": p_l_eye, "right_eye": p_r_eye, "left_ear": p_l_ear, "right_ear": p_r_ear,
        "left_shoulder": p_l_sh, "right_shoulder": p_r_sh, "left_elbow": p_l_el, "right_elbow": p_r_el,
        "left_wrist": p_l_wr, "right_wrist": p_r_wr, "left_hip": p_l_hip, "right_hip": p_r_hip,
        "left_knee": p_l_knee, "right_knee": p_r_knee, "left_ankle": p_l_ankle, "right_ankle": p_r_ankle,
        "left_big_toe": l_bt, "left_small_toe": l_st, "left_heel": l_he,
        "right_big_toe": r_bt, "right_small_toe": r_st, "right_heel": r_he,
        "left_index_mcp": l_im, "left_pinky_mcp": l_pm, "right_index_mcp": r_im, "right_pinky_mcp": r_pm,
    }
    out = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float64)
    for name, p in named.items():
        out[KP[name]] = p
    out[:, 2] += float(root_z_offset_m)
    return out
