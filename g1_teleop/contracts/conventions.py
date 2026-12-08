"""Frame, unit, quaternion and clock conventions shared by every g1_teleop module.

World frame W
  Right-handed. +X forward (the operator's initial facing direction fixed at floor calibration), +Y left, +Z up.
  The floor plane is z = 0. Units: metre, second, radian (velocities m/s, rad/s).

Quaternions
  Unit quaternions, scalar first: [w, x, y, z], everywhere inside g1_teleop (MuJoCo / Mink / GMR convention).
  SciPy uses [x, y, z, w]; convert ONLY through the helpers below so every boundary is tested once.
  The identity rotation is exactly (1, 0, 0, 0).

Clocks (seconds, float)
  capture time  `t_capture_s`: camera PTP device time of an exposure bundle (mean of the valid cameras' device
                timestamps). It is the time base of every perception / retargeting computation (filters, velocities).
  host time     `host_now_s()`: time.perf_counter(); on Linux this is CLOCK_MONOTONIC, shared by all processes on the
                host. Ages across processes (bus, watchdogs) are computed on host time only.
  A capture time is mapped to host time by camera_rig's clock mapper; the two are never mixed silently.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

WORLD_UP = np.array([0.0, 0.0, 1.0])
WORLD_FORWARD = np.array([1.0, 0.0, 0.0])
WORLD_LEFT = np.array([0.0, 1.0, 0.0])
GRAVITY_W = np.array([0.0, 0.0, -9.81])
IDENTITY_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0])


def host_now_s() -> float:
    """Host monotonic time in seconds (time.perf_counter = CLOCK_MONOTONIC on Linux)."""
    return time.perf_counter()


# ---- quaternion order conversions -----------------------------------------------------------------------------------
def quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    """[..., x, y, z, w] (SciPy) -> [..., w, x, y, z] (g1_teleop)."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"quaternion must have 4 components, got shape {q.shape}")
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    """[..., w, x, y, z] (g1_teleop) -> [..., x, y, z, w] (SciPy)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"quaternion must have 4 components, got shape {q.shape}")
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def quat_normalize_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Unit-normalise; raises ValueError on a non-finite or (near) zero quaternion. Sign is kept (no canonicalisation)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.all(np.isfinite(q)) or np.any(n < 1e-9):
        raise ValueError("cannot normalise a non-finite or zero quaternion")
    return q / n


def quat_canonical_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Normalised with w >= 0 (q and -q are the same rotation). Do not apply inside time series (creates jumps)."""
    q = quat_normalize_wxyz(q_wxyz)
    return np.where(q[..., 0:1] < 0.0, -q, q)


def quat_continuous_wxyz(q_prev_wxyz: np.ndarray | None, q_wxyz: np.ndarray) -> np.ndarray:
    """Sign of `q_wxyz` chosen on the same hemisphere as `q_prev_wxyz` (for smooth time series)."""
    q = quat_normalize_wxyz(q_wxyz)
    if q_prev_wxyz is None:
        return q
    return -q if float(np.dot(np.asarray(q_prev_wxyz, dtype=np.float64), q)) < 0.0 else q


def rotation_from_quat_wxyz(q_wxyz: np.ndarray) -> Rotation:
    return Rotation.from_quat(quat_wxyz_to_xyzw(quat_normalize_wxyz(q_wxyz)))


def quat_wxyz_from_rotation(r: Rotation) -> np.ndarray:
    return quat_xyzw_to_wxyz(r.as_quat())


def matrix_from_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    return rotation_from_quat_wxyz(q_wxyz).as_matrix()


def quat_wxyz_from_matrix(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    if not is_rotation_matrix(m):
        raise ValueError("not a proper rotation matrix (orthonormal, det = +1)")
    return quat_wxyz_from_rotation(Rotation.from_matrix(m))


def is_rotation_matrix(m: np.ndarray, tol: float = 1e-6) -> bool:
    m = np.asarray(m, dtype=np.float64)
    if m.shape != (3, 3) or not np.all(np.isfinite(m)):
        return False
    return bool(np.allclose(m.T @ m, np.eye(3), atol=tol) and abs(np.linalg.det(m) - 1.0) < tol)


def quat_angle_rad(q_a_wxyz: np.ndarray, q_b_wxyz: np.ndarray) -> float:
    """Geodesic angle between two orientations, in [0, pi]."""
    a = quat_normalize_wxyz(q_a_wxyz)
    b = quat_normalize_wxyz(q_b_wxyz)
    d = min(1.0, abs(float(np.dot(a, b))))
    return 2.0 * math.acos(d)


# ---- derived angles -------------------------------------------------------------------------------------------------
def yaw_from_quat_wxyz(q_wxyz: np.ndarray) -> float:
    """Heading: angle of the body +X axis projected on the floor, measured from world +X towards +Y (rad)."""
    f = matrix_from_quat_wxyz(q_wxyz)[:, 0]
    return float(math.atan2(f[1], f[0]))


def tilt_rad_from_quat_wxyz(q_wxyz: np.ndarray) -> float:
    """Angle between the body +Z axis and world +Z (rad)."""
    z = matrix_from_quat_wxyz(q_wxyz)[:, 2]
    return float(math.acos(max(-1.0, min(1.0, float(z[2])))))


def roll_pitch_from_quat_wxyz(q_wxyz: np.ndarray) -> tuple[float, float]:
    """Roll (about body X) and pitch (about body Y) of the intrinsic Z-Y-X (yaw-pitch-roll) decomposition (rad)."""
    yaw, pitch, roll = rotation_from_quat_wxyz(q_wxyz).as_euler("ZYX")
    del yaw
    return float(roll), float(pitch)


def projected_gravity_body(q_wxyz: np.ndarray) -> np.ndarray:
    """Unit gravity direction expressed in the body frame (= R^T (0, 0, -1)); (0, 0, -1) when upright."""
    return matrix_from_quat_wxyz(q_wxyz).T @ np.array([0.0, 0.0, -1.0])


def heading_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Yaw-only rotation with the same heading as `q_wxyz`."""
    return quat_wxyz_from_rotation(Rotation.from_euler("z", yaw_from_quat_wxyz(q_wxyz)))
