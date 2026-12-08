"""Shared pure-NumPy anisotropic 2-view observation weighting, conservative 2-view leg gating, and
causal SE(3) Pelvis 6D Moving-Horizon Estimation (MHE) for retargeting routes (GMR-MHE & SMPL-IK v2).

Module contract:
  Inputs:
    - Triangulation 3x3 covariance matrices `cov_3x3` (m^2, world frame W, symmetric PSD or NaN/None).
    - Raw pelvis pose `(p_meas, R_meas)` in world frame W (+X fwd, +Y left, +Z up; m, 3x3 SO(3)) and
      monotonically increasing capture timestamp `t_s` (camera PTP seconds).
    - `Skeleton3D` and calibrated `OperatorCalibrationResult` for `gate_two_view_legs`.
  Outputs:
    - `anisotropic_weight_and_prec`: `(W_3x3, Omega_m_3x3)` directional stiffness matrix and Mahalanobis
      precision matrix (1/m^2) for Cauchy IRLS.
    - `Pelvis6dMheSolver.push_and_solve`: smoothed newest-frame `(p_sm, R_sm)` in W with zero lookahead delay.
    - `gate_two_view_legs`: `(is_2v_mask, used_names)` marking legs (`left/right knee/ankle`) that satisfy
      conservative post-calibration 2-view geometric consistency.
  Units / Frames / Time Base:
    - Metres (m), radians (rad), seconds (s); world frame W; strictly causal on camera PTP `t_capture_s`.
  Failure Behavior:
    - Non-finite or missing `cov_3x3` falls back to conservative isotropic uncertainty (`sigma = 0.04 m`).
    - `Pelvis6dMheSolver` resets its horizon cleanly on time gaps `> reset_gap_s` (default 0.25 s) or non-monotonic
      timestamps; linear solves include Tikhonov damping and `lstsq` fallback so singular matrices never crash.
    - `gate_two_view_legs` returns all-False until `OperatorCalibration` is calibrated, and NEVER upgrades
      calibration samples, trunk (hips/shoulders), arms, toes/heel, or head keypoints.
  Runtime:
    - Pure NumPy (zero MuJoCo/Mink/SciPy dependency; safe in both vision Py3.11 and robot Py3.10 runtimes).
  Verification:
    - `g1_teleop/tests/test_anisotropic_mhe_routes.py`.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np

from ..contracts.keypoints import KP, NUM_KEYPOINTS
from ..contracts.messages import Skeleton3D
from .operator_calibration import OperatorCalibrationResult


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Closed-form Rodrigues exponential map so(3) -> SO(3) (w in rad, shape (3,))."""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    theta2 = wx * wx + wy * wy + wz * wz
    if theta2 < 1e-12:
        return np.array([
            [1.0 - 0.5 * (wy * wy + wz * wz), -wz + 0.5 * wx * wy, wy + 0.5 * wx * wz],
            [wz + 0.5 * wx * wy, 1.0 - 0.5 * (wx * wx + wz * wz), -wx + 0.5 * wy * wz],
            [-wy + 0.5 * wx * wz, wx + 0.5 * wy * wz, 1.0 - 0.5 * (wx * wx + wy * wy)],
        ], dtype=np.float64)
    theta = math.sqrt(theta2)
    a = math.sin(theta) / theta
    b = (1.0 - math.cos(theta)) / theta2
    K = np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Closed-form Rodrigues logarithm SO(3) -> so(3) (axis-angle vector in rad, shape (3,))."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    cos_t = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if cos_t > 1.0 - 1e-7:
        return 0.5 * vee
    if cos_t < -1.0 + 1e-6:
        # Near pi: extract unit axis from diagonal of (R + I)/2
        diag = 0.5 * (np.diag(R) + 1.0)
        k = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[k] = math.sqrt(max(float(diag[k]), 0.0))
        if axis[k] > 1e-9:
            for j in range(3):
                if j != k:
                    axis[j] = 0.5 * float(R[k, j] + R[j, k]) / (2.0 * axis[k])
        n = float(np.linalg.norm(axis))
        if n > 1e-9:
            axis /= n
        else:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return math.pi * axis
    theta = math.acos(cos_t)
    return (0.5 * theta / math.sin(theta)) * vee


def anisotropic_weight_and_prec(
    cov_3x3: np.ndarray | None,
    *,
    w_base: float,
    scale_lin: float = 1.0,
    cov_alpha: float = 1.0,
    sigma_ref_m: float = 0.020,
    sigma_min_m: float = 0.004,
    sigma_max_m: float = 0.25,
    min_axis_ratio: float = 0.04,
    max_axis_ratio: float = 1.0,
    cauchy_floor_m: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a 3x3 triangulation covariance (m^2) into directional stiffness W and Mahalanobis precision Omega_m.

      W       = w_base * V diag(clip(sigma_ref^2 / (sigma_ref^2 + eig_eff), min_axis_ratio, max_axis_ratio)) V^T
      Omega_m = V diag(1 / (eig_eff + cauchy_floor_m^2)) V^T

    Preserves high stiffness along well-observed lateral/vertical axes (e.g., foot lift height) while softening
    selectively along the uncertain 2-view triangulation depth ray.
    """
    if cov_3x3 is None or np.asarray(cov_3x3).shape != (3, 3) or not np.all(np.isfinite(cov_3x3)):
        sig = 0.04
        mult = float(np.clip((sigma_ref_m ** 2) / (sigma_ref_m ** 2 + sig ** 2), min_axis_ratio, max_axis_ratio))
        eye3 = np.eye(3, dtype=np.float64)
        return (float(w_base) * mult) * eye3, (1.0 / (sig ** 2 + cauchy_floor_m ** 2)) * eye3

    c = np.asarray(cov_3x3, dtype=np.float64)
    c = 0.5 * (c + c.T) * (float(cov_alpha) * (float(scale_lin) ** 2))
    eigvals, eigvecs = np.linalg.eigh(c)
    w_eff = np.clip(eigvals, float(sigma_min_m) ** 2, float(sigma_max_m) ** 2)
    mult = np.clip((float(sigma_ref_m) ** 2) / (float(sigma_ref_m) ** 2 + w_eff),
                   float(min_axis_ratio), float(max_axis_ratio))
    W = float(w_base) * ((eigvecs * mult[None, :]) @ eigvecs.T)
    W = 0.5 * (W + W.T)
    prec = (eigvecs * (1.0 / (w_eff + float(cauchy_floor_m) ** 2))[None, :]) @ eigvecs.T
    prec = 0.5 * (prec + prec.T)
    return W, prec


def gate_two_view_legs(
    skeleton: Skeleton3D,
    calibration_result: OperatorCalibrationResult | None,
    *,
    calibrated: bool,
    min_views: int = 3,
    max_reproj_px: float = 10.0,
    bone_tol_ratio: float = 0.18,
    max_min_eig_std_m: float = 0.08,
    cov_m2: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Conservative post-calibration 2-view gate for leg joints ONLY (left/right knee and ankle).

    Never active during calibration; never upgrades trunk (hips/shoulders), arms, toes/heel, or head.
    Returns `(is_2v_mask (27,) bool, used_names tuple[str, ...])`.
    """
    is_2v = np.zeros(NUM_KEYPOINTS, dtype=bool)
    if not calibrated or calibration_result is None:
        return is_2v, ()

    p = np.asarray(skeleton.points_m, dtype=np.float64)
    nv = np.asarray(skeleton.n_views, dtype=np.int64)
    rp = np.asarray(skeleton.reproj_px, dtype=np.float64)
    valid = np.asarray(skeleton.valid, dtype=bool) & np.all(np.isfinite(p), axis=1)
    cov = skeleton.covariance_m2 if cov_m2 is None else cov_m2
    ref_len = calibration_result.segment_lengths_m
    used: list[str] = []

    def _min_eig_ok(k_idx: int) -> bool:
        if cov is None or not np.all(np.isfinite(cov[k_idx])):
            return True
        c = 0.5 * (cov[k_idx] + cov[k_idx].T)
        w = np.linalg.eigvalsh(c)
        return math.sqrt(max(float(w[0]), 0.0)) <= float(max_min_eig_std_m)

    for side in ("left", "right"):
        ih, ik, ia = KP[f"{side}_hip"], KP[f"{side}_knee"], KP[f"{side}_ankle"]
        l_th, l_sh = ref_len.get(f"{side}_thigh"), ref_len.get(f"{side}_shank")
        if not (valid[ih] and nv[ih] >= min_views):
            continue

        knee_ok = bool(valid[ik] and nv[ik] >= min_views)
        if not knee_ok and valid[ik] and nv[ik] == 2 and np.isfinite(rp[ik]) and rp[ik] <= max_reproj_px:
            d_th = float(np.linalg.norm(p[ik] - p[ih]))
            len_ok = (l_th is None) or (abs(d_th - l_th) / max(float(l_th), 1e-6) <= bone_tol_ratio)
            if len_ok and _min_eig_ok(ik):
                knee_ok = True
                is_2v[ik] = True
                used.append(f"{side}_knee")

        if knee_ok and not (valid[ia] and nv[ia] >= min_views):
            if valid[ia] and nv[ia] == 2 and np.isfinite(rp[ia]) and rp[ia] <= max_reproj_px:
                d_sh = float(np.linalg.norm(p[ia] - p[ik]))
                len_ok = (l_sh is None) or (abs(d_sh - l_sh) / max(float(l_sh), 1e-6) <= bone_tol_ratio)
                if len_ok and _min_eig_ok(ia):
                    is_2v[ia] = True
                    used.append(f"{side}_ankle")

    return is_2v, tuple(used)


class Pelvis6dMheSolver:
    """Causal N-frame SE(3) = R^3 x SO(3) sliding-window MHE for pelvis pose (zero lookahead delay).

    Suppresses single-frame Gram-Schmidt pelvis orientation spikes via Cauchy IRLS and 2nd-order linear/angular
    acceleration smoothness (constant angular/linear velocity incurs zero acceleration penalty).
    """

    def __init__(
        self,
        *,
        horizon: int = 8,
        w_pos: float = 4000.0,
        w_rot: float = 1200.0,
        w_pos_acc: float = 2.0e-3,
        w_rot_acc: float = 1.2e-3,
        w_pos_vel: float = 5.0e-2,
        w_rot_vel: float = 2.0e-2,
        w_arr_pos: float = 200.0,
        w_arr_rot: float = 100.0,
        cauchy_pos_m: float = 0.035,
        cauchy_rot_deg: float = 8.0,
        iters: int = 2,
        reset_gap_s: float = 0.25,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if iters < 1:
            raise ValueError("iters must be >= 1")
        if cauchy_pos_m <= 0.0 or cauchy_rot_deg <= 0.0:
            raise ValueError("cauchy scales must be positive")
        self.horizon = int(horizon)
        self.w_pos = float(w_pos)
        self.w_rot = float(w_rot)
        self.w_pos_acc = float(w_pos_acc)
        self.w_rot_acc = float(w_rot_acc)
        self.w_pos_vel = float(w_pos_vel)
        self.w_rot_vel = float(w_rot_vel)
        self.w_arr_pos = float(w_arr_pos)
        self.w_arr_rot = float(w_arr_rot)
        self.c_pos2 = float(cauchy_pos_m) ** 2
        self.c_rot2 = math.radians(float(cauchy_rot_deg)) ** 2
        self.iters = int(iters)
        self.reset_gap_s = float(reset_gap_s)
        self.reset()

    def reset(self) -> None:
        self._win: deque[dict] = deque(maxlen=self.horizon)
        self._P_warm: np.ndarray | None = None
        self._R_warm: list[np.ndarray] | None = None

    def push_and_solve(self, p_meas: np.ndarray, R_meas: np.ndarray, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        p_m = np.asarray(p_meas, dtype=np.float64).copy()
        R_m = np.asarray(R_meas, dtype=np.float64).copy()
        if p_m.shape != (3,) or not np.all(np.isfinite(p_m)):
            raise ValueError("p_meas must be finite shape (3,)")
        if R_m.shape != (3, 3) or not np.all(np.isfinite(R_m)):
            raise ValueError("R_meas must be finite shape (3, 3)")
        t_val = float(t_s)
        if not math.isfinite(t_val):
            raise ValueError("t_s must be finite")

        if self._win and ((t_val - self._win[-1]["t_s"]) > self.reset_gap_s or t_val <= self._win[-1]["t_s"]):
            self.reset()
        self._win.append({"p": p_m, "R": R_m, "t_s": t_val})
        N = len(self._win)
        if N == 1:
            self._P_warm = p_m[None, :].copy()
            self._R_warm = [R_m.copy()]
            return p_m, R_m

        if self._P_warm is None or self._R_warm is None:
            P = np.stack([f["p"] for f in self._win])
            Rs = [f["R"].copy() for f in self._win]
            p_arr, R_arr = P[0].copy(), Rs[0].copy()
        elif self._P_warm.shape[0] < self.horizon:
            P = np.vstack([self._P_warm, p_m[None, :]])
            Rs = list(self._R_warm) + [R_m.copy()]
            p_arr, R_arr = self._P_warm[0].copy(), self._R_warm[0].copy()
        else:
            dp_last = self._P_warm[-1] - self._P_warm[-2]
            dw_last = so3_log(self._R_warm[-2].T @ self._R_warm[-1])
            P = np.vstack([self._P_warm[1:], (self._P_warm[-1] + 0.5 * dp_last)[None, :]])
            Rs = list(self._R_warm[1:]) + [self._R_warm[-1] @ so3_exp(0.5 * dw_last)]
            p_arr, R_arr = self._P_warm[1].copy(), self._R_warm[1].copy()

        ts = [f["t_s"] for f in self._win]
        dts = [max(0.005, min(ts[k + 1] - ts[k], 0.1)) for k in range(N - 1)]
        n3 = 3 * N
        I3 = np.eye(3, dtype=np.float64)

        # 1. Position MHE in R^3
        Hp_temp = np.zeros((n3, n3), dtype=np.float64)
        for k in range(N - 1):
            wv = self.w_pos_vel / (dts[k] ** 2)
            s0, s1 = slice(3 * k, 3 * k + 3), slice(3 * (k + 1), 3 * (k + 1) + 3)
            Hp_temp[s0, s0] += wv * I3
            Hp_temp[s1, s1] += wv * I3
            Hp_temp[s0, s1] -= wv * I3
            Hp_temp[s1, s0] -= wv * I3
        for k in range(1, N - 1):
            dt_m = 0.5 * (dts[k - 1] + dts[k])
            wa = self.w_pos_acc / (dt_m ** 4)
            for ia, ca in ((k - 1, 1.0), (k, -2.0), (k + 1, 1.0)):
                sa = slice(3 * ia, 3 * ia + 3)
                for ib, cb in ((k - 1, 1.0), (k, -2.0), (k + 1, 1.0)):
                    sb = slice(3 * ib, 3 * ib + 3)
                    Hp_temp[sa, sb] += (wa * ca * cb) * I3

        for _ in range(self.iters):
            pf = P.reshape(-1)
            Hp = Hp_temp.copy()
            gp = Hp_temp @ pf
            Hp[:3, :3] += self.w_arr_pos * I3
            gp[:3] += self.w_arr_pos * (P[0] - p_arr)
            for k, fr in enumerate(self._win):
                sl = slice(3 * k, 3 * k + 3)
                r = P[k] - fr["p"]
                rw = 1.0 / (1.0 + float(r @ r) / self.c_pos2)
                wp = rw * self.w_pos
                Hp[sl, sl] += wp * I3
                gp[sl] += wp * r
            Hp_reg = Hp + 1e-6 * np.eye(n3, dtype=np.float64)
            try:
                dp = -np.linalg.solve(Hp_reg, gp)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(Hp_reg, gp, rcond=None)[0]
            P = (pf + dp).reshape(N, 3)

        # 2. Orientation MHE on SO(3)
        for _ in range(self.iters):
            Hr = np.zeros((n3, n3), dtype=np.float64)
            gr = np.zeros(n3, dtype=np.float64)
            Hr[:3, :3] += self.w_arr_rot * I3
            gr[:3] += self.w_arr_rot * so3_log(R_arr.T @ Rs[0])
            for k, fr in enumerate(self._win):
                sl = slice(3 * k, 3 * k + 3)
                e_m = so3_log(fr["R"].T @ Rs[k])
                rw = 1.0 / (1.0 + float(e_m @ e_m) / self.c_rot2)
                wr = rw * self.w_rot
                Hr[sl, sl] += wr * I3
                gr[sl] += wr * e_m
            omegas = [so3_log(Rs[k].T @ Rs[k + 1]) / dts[k] for k in range(N - 1)]
            for k in range(N - 1):
                wv = self.w_rot_vel / (dts[k] ** 2)
                s0, s1 = slice(3 * k, 3 * k + 3), slice(3 * (k + 1), 3 * (k + 1) + 3)
                r_v = omegas[k] * dts[k]
                Hr[s0, s0] += wv * I3
                Hr[s1, s1] += wv * I3
                Hr[s0, s1] -= wv * I3
                Hr[s1, s0] -= wv * I3
                gr[s0] -= wv * r_v
                gr[s1] += wv * r_v
            for k in range(1, N - 1):
                dt_m = 0.5 * (dts[k - 1] + dts[k])
                wa = self.w_rot_acc / (dt_m ** 2)
                r_a = omegas[k] - omegas[k - 1]
                terms = (
                    (k - 1, 1.0 / dts[k - 1]),
                    (k, -(1.0 / dts[k] + 1.0 / dts[k - 1])),
                    (k + 1, 1.0 / dts[k]),
                )
                for ia, ca in terms:
                    sa = slice(3 * ia, 3 * ia + 3)
                    gr[sa] += (wa * ca) * r_a
                    for ib, cb in terms:
                        sb = slice(3 * ib, 3 * ib + 3)
                        Hr[sa, sb] += (wa * ca * cb) * I3
            Hr_reg = Hr + 1e-5 * np.eye(n3, dtype=np.float64)
            try:
                dr = -np.linalg.solve(Hr_reg, gr)
            except np.linalg.LinAlgError:
                dr = -np.linalg.lstsq(Hr_reg, gr, rcond=None)[0]
            for k in range(N):
                Rs[k] = Rs[k] @ so3_exp(dr[3 * k:3 * k + 3])

        self._P_warm = P.copy()
        self._R_warm = [R.copy() for R in Rs]
        return P[-1].copy(), Rs[-1].copy()
