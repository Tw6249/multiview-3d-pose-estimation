"""Ported from g1_imitation/core/s2_triangulation.py (git 97c45ce + working tree 2026-11-11). Changes:
(1) public API takes contracts Keypoints2D + RigCalibration (camera order = k2d.camera_serials looked up in the rig;
undistortion with that rig's K / dist inside); (2) only the consensus path is kept (the literal two-round DLT was
falsified by the strict xfail in tests/test_s2_triangulation.py: 64 mm MPJPE with 2/6 outlier cameras);
(3) n_views is the TRUE number of inlier cameras (the old kernel reported max(2, inliers), a clamped metric) and a
point with fewer than `min_inlier_views` inliers is rejected (NaN) instead of being reported; (4) reproj_px is the
mean error of the inlier cameras (old: robust-weighted mean over all cameras), and the covariance scale uses it;
(5) the inter-frame displacement CLAMP (which moved a measured point towards the previous one, i.e. invented a point)
is replaced by a reject-only per-joint speed gate using real capture-time dt; (6) numba fastmath is restricted to
IEEE-safe flags (no nnan / ninf): measured 2026-11-11 with numba 0.68, the old fastmath=True build folded the
isfinite() checks away, counted NaN / Inf pixels carrying a confidence as candidate views and then failed the solve
(or raised ZeroDivisionError) - a latent defect of the old S2 that its backend never triggered; no on-disk numba cache
(no generated files inside g1_teleop/); without numba the same kernel runs as plain Python (exact, ~3.3 ms / frame);
(7) per-camera inlier mask, candidate counts and per-joint status codes are returned.

Multi-view triangulation of golden-27 keypoints (重构方案 §3.2, "vectorised confidence-weighted DLT + consensus").

Input   Keypoints2D k2d: uvc (N, 27, 3) = [u, v, c] in ORIGINAL distorted pixels of each camera, c in [0, 1];
        RigCalibration rig containing every k2d.camera_serials entry (K, dist, R_w2c, t_w2c; image size must be the
        size the 2D keypoints refer to - the caller checks binning, see pipeline.py).
Steps   (a) undistort each camera's points with cv2.undistortPointsIter (P = K, 1e-6 px convergence);
        (b) per joint, candidate cameras = c >= min_confidence and finite pixels; < 2 candidates -> "few_views";
        (c) consensus seed: confidence^2-weighted inhomogeneous DLT on all candidates, every leave-one-out subset and
            (if >= 4 candidates and the 2nd-worst residual of the best seed > 0.45 tau) every leave-two-out subset,
            each scored by a Cauchy loss sum c^2 r^2 / (1 + r^2), r = e / tau; softmin blend of the near-best seeds;
        (d) 3 iterations of Cauchy-rational IRLS (weights c^4 / (1 + r^2)^3 / z^2) over all candidates;
        (e) inlier cameras = reprojection error <= reprojection_inlier_px; < min_inlier_views -> "no_consensus".
        (f) speed gate (stateful, optional): a point farther than max_joint_speed_m_s * (t - t_last) from the last
            ACCEPTED point of that joint (accepted within max_history_gap_s) is rejected ("speed"); never moved.
Output  TriangulationResult: points_m (27, 3) m in world W (NaN unless status "ok"), valid (27,), n_views (27,)
        inlier cameras (0 when invalid), reproj_px (27,) mean inlier error px (NaN when invalid), covariance_m2
        (27, 3, 3) heuristic (sigma0 = 2 px pixel noise, inverse weighted normal matrix; NOT a calibrated
        uncertainty), inlier_mask (N, 27), n_candidates (27,), status (27,) codes STATUS_*, solve_ms / undistort_ms.
Units / frames: metres, world W (+X fwd, +Y left, +Z up, floor z = 0), pixels of the calibrated image size.
Time base: k2d.t_capture_s (camera PTP seconds), used only by the speed gate; it must strictly increase while the
        history is used (ValueError otherwise; reset() after a replay jump).
Failure behaviour: unknown points are NaN with a status code, never extrapolated or clamped; a serial missing from the
        rig, bad shapes or a non-finite capture time raise ValueError; non-zero distortion without cv2 raises
        ImportError (the vision runtime has cv2; the robot runtime does not need triangulation).
Verified by g1_teleop/tests/test_perc_core_triangulation.py: synthetic 4-camera rig and the real rig (calib_rig_bin2)
        with live-log skeletons + 1-3 px noise (median error < 1 cm; measured 7.0 / 6.8 mm, equal to the nonlinear
        least-squares optimum: at a fixed 3 px the median is 10.5-10.9 mm on this geometry), the old 6-camera 120 px
        outlier test (MPJPE < 8 mm), continuity across the inlier threshold, a 40 px single-view outlier rejected
        from the inliers, < 2 views -> NaN, speed gate rejects without moving points, compiled == plain-Python kernel
        and numpy-DLT parity on random inputs.
Known limits (measured, simulation): two views cannot detect an error along their epipolar line; with 2 of 4 views
        corrupted by 40 px about 25 % of joints come out valid with > 3 cm error (strict xfail in the tests).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from ..config import load_config
from ..contracts.camera import RigCalibration
from ..contracts.keypoints import NUM_KEYPOINTS
from ..contracts.messages import Keypoints2D

try:                                    # vision runtime: numba 0.68; robot runtime: absent -> plain Python kernel
    import numba as _numba
except ImportError:                     # pragma: no cover - depends on the runtime
    _numba = None

HAVE_NUMBA = _numba is not None
# IEEE-safe fast-math subset: reassociation / contraction / reciprocal approximations, but NOT 'nnan' / 'ninf'
# (with those, LLVM may fold np.isfinite(x) to True and NaN inputs would silently pass the candidate test).
FASTMATH_FLAGS = frozenset({"nsz", "arcp", "contract", "afn", "reassoc"})

STATUS_OK = 0
STATUS_FEW_VIEWS = 1        # fewer than 2 cameras with confidence >= min_confidence and finite pixels
STATUS_SOLVE_FAILED = 2     # every candidate subset was degenerate (singular normal equations)
STATUS_NO_CONSENSUS = 3     # fewer than min_inlier_views cameras within reprojection_inlier_px of the solution
STATUS_SPEED = 4            # rejected by the inter-frame speed gate
STATUS_NAMES = ("ok", "few_views", "solve_failed", "no_consensus", "speed")

TRIANGULATION_KEYS = ("min_confidence", "reprojection_inlier_px", "min_inlier_views", "max_joint_speed_m_s",
                      "max_history_gap_s")
_META_KEYS = ("source", "notes")


def _jit(fn):
    if _numba is None:
        fn.py_func = fn                 # same attribute as a numba dispatcher, so parity tests run everywhere
        return fn
    return _numba.njit(cache=False, nogil=True, fastmath=set(FASTMATH_FLAGS))(fn)


def check_section(cfg: dict, keys: tuple[str, ...], name: str) -> None:
    """Strict config section check: every key present, no unknown key (typos must not be ignored silently)."""
    missing = [k for k in keys if k not in cfg]
    unknown = [k for k in cfg if k not in keys and k not in _META_KEYS]
    if missing or unknown:
        raise ValueError(f"perception_3d.{name}: missing keys {missing}, unknown keys {unknown}")


# ---- numba kernel ---------------------------------------------------------------------------------------------------
@_jit
def _solve_dlt_3x3(uvc_j, proj, cams, n_sub):
    """Confidence^2-row-weighted inhomogeneous DLT on cameras cams[:n_sub]: closed-form 3x3 normal equations."""
    if n_sub < 2:
        return np.nan, np.nan, np.nan, False
    m00 = 0.0
    m01 = 0.0
    m02 = 0.0
    m11 = 0.0
    m12 = 0.0
    m22 = 0.0
    r0 = 0.0
    r1 = 0.0
    r2 = 0.0
    for idx in range(n_sub):
        k = cams[idx]
        u = uvc_j[k, 0]
        v = uvc_j[k, 1]
        c = uvc_j[k, 2]
        w2 = (c * c) * (c * c)
        ax0 = u * proj[k, 2, 0] - proj[k, 0, 0]
        ax1 = u * proj[k, 2, 1] - proj[k, 0, 1]
        ax2 = u * proj[k, 2, 2] - proj[k, 0, 2]
        bx = proj[k, 0, 3] - u * proj[k, 2, 3]
        ay0 = v * proj[k, 2, 0] - proj[k, 1, 0]
        ay1 = v * proj[k, 2, 1] - proj[k, 1, 1]
        ay2 = v * proj[k, 2, 2] - proj[k, 1, 2]
        by = proj[k, 1, 3] - v * proj[k, 2, 3]
        m00 += w2 * (ax0 * ax0 + ay0 * ay0)
        m01 += w2 * (ax0 * ax1 + ay0 * ay1)
        m02 += w2 * (ax0 * ax2 + ay0 * ay2)
        m11 += w2 * (ax1 * ax1 + ay1 * ay1)
        m12 += w2 * (ax1 * ax2 + ay1 * ay2)
        m22 += w2 * (ax2 * ax2 + ay2 * ay2)
        r0 += w2 * (ax0 * bx + ay0 * by)
        r1 += w2 * (ax1 * bx + ay1 * by)
        r2 += w2 * (ax2 * bx + ay2 * by)
    c00 = m11 * m22 - m12 * m12
    c01 = -(m01 * m22 - m12 * m02)
    c02 = m01 * m12 - m11 * m02
    det = m00 * c00 + m01 * c01 + m02 * c02
    if abs(det) < 1e-12:
        return np.nan, np.nan, np.nan, False
    inv_det = 1.0 / det
    c11 = m00 * m22 - m02 * m02
    c12 = -(m00 * m12 - m01 * m02)
    c22 = m00 * m11 - m01 * m01
    x = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det
    y = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det
    z = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det
    return x, y, z, True


@_jit
def _reproj_error(x, y, z, u, v, proj, k):
    """Pixel reprojection error of (x, y, z) in camera k; 1e9 if the point is not in front of the camera."""
    zc = proj[k, 2, 0] * x + proj[k, 2, 1] * y + proj[k, 2, 2] * z + proj[k, 2, 3]
    if zc <= 1e-6:
        return 1e9
    inv_zc = 1.0 / zc
    du = u - (proj[k, 0, 0] * x + proj[k, 0, 1] * y + proj[k, 0, 2] * z + proj[k, 0, 3]) * inv_zc
    dv = v - (proj[k, 1, 0] * x + proj[k, 1, 1] * y + proj[k, 1, 2] * z + proj[k, 1, 3]) * inv_zc
    return math.sqrt(du * du + dv * dv)


@_jit
def _cauchy_loss(x, y, z, uvc_j, proj, cams, m, tau_sq):
    """(sum_k c_k^2 r_k^2 / (1 + r_k^2), largest error, second largest error) over cameras cams[:m]."""
    loss = 0.0
    e1 = 0.0
    e2 = 0.0
    for idx in range(m):
        k = cams[idx]
        e = _reproj_error(x, y, z, uvc_j[k, 0], uvc_j[k, 1], proj, k)
        if e > e1:
            e2 = e1
            e1 = e
        elif e > e2:
            e2 = e
        r2 = (e * e) / tau_sq
        c = uvc_j[k, 2]
        loss += (c * c) * (r2 / (1.0 + r2))
    return loss, e1, e2


@_jit
def triangulate_kernel(uvc, proj, c_min, tau_px, min_views):
    """Consensus + IRLS triangulation of every joint. uvc (N, J, 3) UNDISTORTED [u, v, c]; proj (N, 3, 4).

    Returns points (J, 3), covariance (J, 3, 3), reproj_px (J,), n_views (J,), n_candidates (J,),
    inlier mask (N, J) and status (J,); rows of rejected joints are NaN / 0 / False with their status code.
    """
    n_cams = uvc.shape[0]
    n_joints = uvc.shape[1]
    out_pts = np.full((n_joints, 3), np.nan)
    out_cov = np.full((n_joints, 3, 3), np.nan)
    out_reproj = np.full(n_joints, np.nan)
    out_nviews = np.zeros(n_joints, dtype=np.int64)
    out_ncand = np.zeros(n_joints, dtype=np.int64)
    out_inlier = np.zeros((n_cams, n_joints), dtype=np.bool_)
    out_status = np.zeros(n_joints, dtype=np.int64)

    valid_cams = np.empty(n_cams, dtype=np.int64)
    trial_cams = np.empty(n_cams, dtype=np.int64)
    errs = np.empty(n_cams, dtype=np.float64)
    max_cands = 1 + n_cams + (n_cams * (n_cams - 1)) // 2
    cand_x = np.empty(max_cands, dtype=np.float64)
    cand_y = np.empty(max_cands, dtype=np.float64)
    cand_z = np.empty(max_cands, dtype=np.float64)
    cand_loss = np.empty(max_cands, dtype=np.float64)
    tau_sq = tau_px * tau_px
    sigma0_px_sq = 4.0                      # nominal 2 px detector noise (heuristic covariance scale)

    for j in range(n_joints):
        uvc_j = uvc[:, j, :]
        m = 0
        for k in range(n_cams):
            c = uvc_j[k, 2]
            if c >= c_min and np.isfinite(uvc_j[k, 0]) and np.isfinite(uvc_j[k, 1]) and np.isfinite(c):
                valid_cams[m] = k
                m += 1
        out_ncand[j] = m
        if m < 2:
            out_status[j] = 1               # STATUS_FEW_VIEWS
            continue

        # -- consensus seeds: all cameras, leave-one-out, leave-two-out
        n_c = 0
        best_loss = 1e18
        best_second = 1e18
        xa, ya, za, oka = _solve_dlt_3x3(uvc_j, proj, valid_cams, m)
        if oka:
            loss, e1, e2 = _cauchy_loss(xa, ya, za, uvc_j, proj, valid_cams, m, tau_sq)
            cand_x[n_c] = xa
            cand_y[n_c] = ya
            cand_z[n_c] = za
            cand_loss[n_c] = loss
            n_c += 1
            best_loss = loss
            best_second = e2
        if m >= 3:
            for d1 in range(m):
                t_cnt = 0
                for idx in range(m):
                    if idx != d1:
                        trial_cams[t_cnt] = valid_cams[idx]
                        t_cnt += 1
                xt, yt, zt, okt = _solve_dlt_3x3(uvc_j, proj, trial_cams, t_cnt)
                if not okt:
                    continue
                loss, e1, e2 = _cauchy_loss(xt, yt, zt, uvc_j, proj, valid_cams, m, tau_sq)
                cand_x[n_c] = xt
                cand_y[n_c] = yt
                cand_z[n_c] = zt
                cand_loss[n_c] = loss
                n_c += 1
                if loss < best_loss:
                    best_loss = loss
                    best_second = e2
        if m >= 4 and best_second > 0.45 * tau_px:
            for d1 in range(m - 1):
                for d2 in range(d1 + 1, m):
                    t_cnt = 0
                    for idx in range(m):
                        if idx != d1 and idx != d2:
                            trial_cams[t_cnt] = valid_cams[idx]
                            t_cnt += 1
                    xt, yt, zt, okt = _solve_dlt_3x3(uvc_j, proj, trial_cams, t_cnt)
                    if not okt:
                        continue
                    loss, e1, e2 = _cauchy_loss(xt, yt, zt, uvc_j, proj, valid_cams, m, tau_sq)
                    cand_x[n_c] = xt
                    cand_y[n_c] = yt
                    cand_z[n_c] = zt
                    cand_loss[n_c] = loss
                    n_c += 1
                    if loss < best_loss:
                        best_loss = loss
        if n_c == 0:
            out_status[j] = 2               # STATUS_SOLVE_FAILED
            continue

        # -- smooth softmin blend of the near-best seeds (continuous in the inputs)
        sum_w = 0.0
        x0 = 0.0
        y0 = 0.0
        z0 = 0.0
        for i_c in range(n_c):
            dl = cand_loss[i_c] - best_loss
            if dl < 2.5:
                w_s = math.exp(-15.0 * dl)
                x0 += w_s * cand_x[i_c]
                y0 += w_s * cand_y[i_c]
                z0 += w_s * cand_z[i_c]
                sum_w += w_s
        if sum_w <= 1e-12:
            out_status[j] = 2
            continue
        x0 /= sum_w
        y0 /= sum_w
        z0 /= sum_w

        # -- 3 iterations of Cauchy-rational IRLS over all candidate cameras
        c00 = 0.0
        c01 = 0.0
        c02 = 0.0
        c11 = 0.0
        c12 = 0.0
        c22 = 0.0
        det = 0.0
        for _ in range(3):
            m00 = 0.0
            m01 = 0.0
            m02 = 0.0
            m11 = 0.0
            m12 = 0.0
            m22 = 0.0
            r0 = 0.0
            r1 = 0.0
            r2 = 0.0
            for idx in range(m):
                k = valid_cams[idx]
                u = uvc_j[k, 0]
                v = uvc_j[k, 1]
                c = uvc_j[k, 2]
                zc = proj[k, 2, 0] * x0 + proj[k, 2, 1] * y0 + proj[k, 2, 2] * z0 + proj[k, 2, 3]
                if zc < 0.1:
                    zc = 0.1
                inv_zc = 1.0 / zc
                du = u - (proj[k, 0, 0] * x0 + proj[k, 0, 1] * y0 + proj[k, 0, 2] * z0 + proj[k, 0, 3]) * inv_zc
                dv = v - (proj[k, 1, 0] * x0 + proj[k, 1, 1] * y0 + proj[k, 1, 2] * z0 + proj[k, 1, 3]) * inv_zc
                denom = 1.0 + (du * du + dv * dv) / tau_sq
                w = (c * c) * (c * c) * (inv_zc * inv_zc) / (denom * denom * denom)
                ax0 = u * proj[k, 2, 0] - proj[k, 0, 0]
                ax1 = u * proj[k, 2, 1] - proj[k, 0, 1]
                ax2 = u * proj[k, 2, 2] - proj[k, 0, 2]
                bx = proj[k, 0, 3] - u * proj[k, 2, 3]
                ay0 = v * proj[k, 2, 0] - proj[k, 1, 0]
                ay1 = v * proj[k, 2, 1] - proj[k, 1, 1]
                ay2 = v * proj[k, 2, 2] - proj[k, 1, 2]
                by = proj[k, 1, 3] - v * proj[k, 2, 3]
                m00 += w * (ax0 * ax0 + ay0 * ay0)
                m01 += w * (ax0 * ax1 + ay0 * ay1)
                m02 += w * (ax0 * ax2 + ay0 * ay2)
                m11 += w * (ax1 * ax1 + ay1 * ay1)
                m12 += w * (ax1 * ax2 + ay1 * ay2)
                m22 += w * (ax2 * ax2 + ay2 * ay2)
                r0 += w * (ax0 * bx + ay0 * by)
                r1 += w * (ax1 * bx + ay1 * by)
                r2 += w * (ax2 * bx + ay2 * by)
            c00 = m11 * m22 - m12 * m12
            c01 = -(m01 * m22 - m12 * m02)
            c02 = m01 * m12 - m11 * m02
            det = m00 * c00 + m01 * c01 + m02 * c02
            if abs(det) < 1e-12:
                break
            inv_det = 1.0 / det
            c11 = m00 * m22 - m02 * m02
            c12 = -(m00 * m12 - m01 * m02)
            c22 = m00 * m11 - m01 * m01
            x0 = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det
            y0 = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det
            z0 = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det

        # -- inlier cameras and their mean reprojection error
        n_inl = 0
        e_sum = 0.0
        for idx in range(m):
            k = valid_cams[idx]
            e = _reproj_error(x0, y0, z0, uvc_j[k, 0], uvc_j[k, 1], proj, k)
            errs[idx] = e
            if e <= tau_px:
                n_inl += 1
                e_sum += e
        if n_inl < min_views or n_inl < 2:
            out_status[j] = 3               # STATUS_NO_CONSENSUS
            continue
        for idx in range(m):
            if errs[idx] <= tau_px:
                out_inlier[valid_cams[idx], j] = True
        mean_e = e_sum / n_inl
        out_pts[j, 0] = x0
        out_pts[j, 1] = y0
        out_pts[j, 2] = z0
        out_nviews[j] = n_inl
        out_reproj[j] = mean_e
        if abs(det) >= 1e-12:
            s = (sigma0_px_sq + mean_e * mean_e) / det
            out_cov[j, 0, 0] = c00 * s
            out_cov[j, 0, 1] = c01 * s
            out_cov[j, 0, 2] = c02 * s
            out_cov[j, 1, 0] = c01 * s
            out_cov[j, 1, 1] = c11 * s
            out_cov[j, 1, 2] = c12 * s
            out_cov[j, 2, 0] = c02 * s
            out_cov[j, 2, 1] = c12 * s
            out_cov[j, 2, 2] = c22 * s
    return out_pts, out_cov, out_reproj, out_nviews, out_ncand, out_inlier, out_status


_WARM = False


def warmup() -> float:
    """Compile the kernel once per process (numba); returns the seconds it took (0 if already compiled)."""
    global _WARM
    if _WARM:
        return 0.0
    t0 = time.perf_counter()
    P = np.zeros((4, 3, 4))
    for k in range(4):
        P[k, 0, 0] = P[k, 1, 1] = 700.0
        P[k, 0, 2] = 400.0 + 10.0 * k
        P[k, 1, 2] = 300.0
        P[k, 2, 2] = 1.0
        P[k, 0, 3] = 100.0 * k
        P[k, 2, 3] = 3.0
    uvc = np.full((4, NUM_KEYPOINTS, 3), 0.9)
    triangulate_kernel(uvc, P, 0.3, 15.0, 2)
    _WARM = True
    return time.perf_counter() - t0


# ---- numpy reference implementations (tests, offline checks) -------------------------------------------------------
def weighted_dlt_numpy(uv: np.ndarray, conf: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Plain-numpy reference of the kernel's seed solver: rows weighted by c^2, least squares on X (3,)."""
    uv = np.asarray(uv, np.float64)
    w = np.asarray(conf, np.float64) ** 2
    P = np.asarray(P, np.float64)
    rows_u = w[:, None] * (uv[:, 0:1] * P[:, 2, :] - P[:, 0, :])
    rows_v = w[:, None] * (uv[:, 1:2] * P[:, 2, :] - P[:, 1, :])
    A = np.concatenate([rows_u, rows_v], axis=0)
    return np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)[0]


def homogeneous_dlt_numpy(uv: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Textbook unweighted homogeneous DLT (SVD) of one point; exact for noise-free undistorted observations."""
    uv = np.asarray(uv, np.float64)
    P = np.asarray(P, np.float64)
    A = np.concatenate([uv[:, 0:1] * P[:, 2, :] - P[:, 0, :], uv[:, 1:2] * P[:, 2, :] - P[:, 1, :]], axis=0)
    X = np.linalg.svd(A)[2][-1]
    return X[:3] / X[3]


# ---- undistortion ---------------------------------------------------------------------------------------------------
def undistort_keypoints(uvc: np.ndarray, K_list, dist_list) -> np.ndarray:
    """(N, J, 3) original-pixel [u, v, c] -> undistorted pixels on the ideal pinhole plane of the same K (P = K).

    Points with c == 0 or non-finite pixels are left untouched (they are ignored downstream). A camera with all-zero
    distortion needs no cv2. Convergence: cv2.undistortPointsIter, 50 iterations or 1e-6 px reprojection error.
    """
    out = np.array(uvc, dtype=np.float64, copy=True)
    if out.ndim != 3 or out.shape[2] != 3 or len(K_list) != out.shape[0] or len(dist_list) != out.shape[0]:
        raise ValueError(f"undistort_keypoints: uvc {out.shape} vs {len(K_list)} K / {len(dist_list)} dist")
    cv2 = None
    for c in range(out.shape[0]):
        d = np.asarray(dist_list[c], dtype=np.float64).ravel()
        if not np.any(np.abs(d) > 0.0):
            continue
        m = (out[c, :, 2] > 0.0) & np.all(np.isfinite(out[c, :, :2]), axis=1)
        if not np.any(m):
            continue
        if cv2 is None:
            try:
                import cv2  # noqa: F811 - lazy: only needed for distorted cameras
            except ImportError as e:      # pragma: no cover - robot runtime
                raise ImportError("undistorting keypoints needs OpenCV (vision runtime)") from e
        pts = np.ascontiguousarray(out[c, m, :2].reshape(-1, 1, 2))
        K = np.asarray(K_list[c], dtype=np.float64)
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-6)
        und = cv2.undistortPointsIter(pts, K, d, None, K, crit)
        out[c, m, :2] = und.reshape(-1, 2)
    return out


# ---- public API -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TriangulationResult:
    """One bundle's triangulation (see module docstring for units and semantics)."""
    seq: int
    t_capture_s: float
    camera_serials: tuple[str, ...]
    points_m: np.ndarray            # (27, 3) NaN unless status == STATUS_OK
    valid: np.ndarray               # (27,) bool
    n_views: np.ndarray             # (27,) int64 inlier cameras, 0 when invalid
    reproj_px: np.ndarray           # (27,) mean inlier reprojection error px, NaN when invalid
    covariance_m2: np.ndarray       # (27, 3, 3) heuristic, NaN when invalid or degenerate
    inlier_mask: np.ndarray         # (N, 27) bool, camera supported the joint
    n_candidates: np.ndarray        # (27,) cameras with c >= min_confidence and finite pixels
    status: np.ndarray              # (27,) STATUS_* codes
    solve_ms: float                 # kernel wall time
    undistort_ms: float

    def status_counts(self) -> dict[str, int]:
        return {name: int(np.count_nonzero(self.status == code)) for code, name in enumerate(STATUS_NAMES)}


class MultiViewTriangulator:
    """Stateful wrapper: undistort -> consensus/IRLS kernel -> per-joint speed gate (config: perception_3d.json)."""

    def __init__(self, cfg: dict | None = None) -> None:
        c = dict(load_config("perception_3d")["triangulation"] if cfg is None else cfg)
        check_section(c, TRIANGULATION_KEYS, "triangulation")
        self.min_confidence = float(c["min_confidence"])
        self.reprojection_inlier_px = float(c["reprojection_inlier_px"])
        self.min_inlier_views = int(c["min_inlier_views"])
        self.max_joint_speed_m_s = None if c["max_joint_speed_m_s"] is None else float(c["max_joint_speed_m_s"])
        self.max_history_gap_s = float(c["max_history_gap_s"])
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if not self.reprojection_inlier_px > 0.0:
            raise ValueError("reprojection_inlier_px must be positive")
        if self.min_inlier_views < 2:
            raise ValueError("min_inlier_views must be >= 2 (one ray does not fix a 3D point)")
        if self.max_joint_speed_m_s is not None and not self.max_joint_speed_m_s > 0.0:
            raise ValueError("max_joint_speed_m_s must be positive or null (gate disabled)")
        if not self.max_history_gap_s > 0.0:
            raise ValueError("max_history_gap_s must be positive")
        self._cache: tuple | None = None
        self.reset()
        warmup()

    def reset(self) -> None:
        """Forget the speed-gate history (call after a replay jump or a new session)."""
        self._last_pts = np.full((NUM_KEYPOINTS, 3), np.nan)
        self._last_t = np.full(NUM_KEYPOINTS, np.nan)
        self._last_frame_t: float | None = None

    def rig_arrays(self, rig: RigCalibration, serials: tuple[str, ...]):
        """(P (N, 3, 4), [K], [dist]) of `serials` in that order (cached for the last rig / order)."""
        if self._cache is not None and self._cache[0] is rig and self._cache[1] == serials:
            return self._cache[2]
        try:
            cams = [rig.camera(s) for s in serials]
        except KeyError as e:
            raise ValueError(f"camera {e.args[0]!r} of the keypoints is not in the rig {rig.serials}") from None
        arrays = (np.ascontiguousarray(np.stack([cam.P for cam in cams]), dtype=np.float64),
                  [np.asarray(cam.K, np.float64) for cam in cams], [np.asarray(cam.dist, np.float64) for cam in cams])
        self._cache = (rig, serials, arrays)
        return arrays

    def process(self, k2d: Keypoints2D, rig: RigCalibration, *, use_history: bool = True) -> TriangulationResult:
        serials = tuple(k2d.camera_serials)
        uvc = np.asarray(k2d.uvc, dtype=np.float64)
        if uvc.shape != (len(serials), NUM_KEYPOINTS, 3):
            raise ValueError(f"uvc shape {uvc.shape} does not match {len(serials)} cameras x 27 x 3")
        t = float(k2d.t_capture_s)
        if not math.isfinite(t):
            raise ValueError("t_capture_s must be finite")
        if use_history and self._last_frame_t is not None and not t > self._last_frame_t:
            raise ValueError(f"t_capture_s must strictly increase ({t} after {self._last_frame_t}); call reset()")
        P, Ks, dists = self.rig_arrays(rig, serials)

        t0 = time.perf_counter()
        und = undistort_keypoints(uvc, Ks, dists)
        t1 = time.perf_counter()
        pts, cov, reproj, nviews, ncand, inlier, status = triangulate_kernel(
            np.ascontiguousarray(und), P, self.min_confidence, self.reprojection_inlier_px, self.min_inlier_views)
        t2 = time.perf_counter()

        if use_history:
            if self.max_joint_speed_m_s is not None:
                dt_j = t - self._last_t                                     # NaN where never accepted
                with np.errstate(invalid="ignore"):
                    check = (status == STATUS_OK) & np.isfinite(dt_j) & (dt_j <= self.max_history_gap_s)
                idx = np.flatnonzero(check)
                if idx.size:
                    dist = np.linalg.norm(pts[idx] - self._last_pts[idx], axis=1)
                    bad = idx[dist > self.max_joint_speed_m_s * dt_j[idx]]
                    if bad.size:
                        status[bad] = STATUS_SPEED
                        pts[bad] = np.nan
                        cov[bad] = np.nan
                        reproj[bad] = np.nan
                        nviews[bad] = 0
                        inlier[:, bad] = False
            ok = status == STATUS_OK
            self._last_pts[ok] = pts[ok]
            self._last_t[ok] = t
            self._last_frame_t = t

        return TriangulationResult(
            seq=int(k2d.seq), t_capture_s=t, camera_serials=serials, points_m=pts, valid=status == STATUS_OK,
            n_views=nviews, reproj_px=reproj, covariance_m2=cov, inlier_mask=inlier, n_candidates=ncand,
            status=status, solve_ms=(t2 - t1) * 1e3, undistort_ms=(t1 - t0) * 1e3)
