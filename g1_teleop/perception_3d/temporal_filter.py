"""Ported from g1_imitation/core/s3_temporal_filter.py (git 97c45ce + working tree 2026-11-11). Changes: ports
VectorizedOneEuroFilter3D and AnisotropicKalmanFilter3D as one filter object with mode "one_euro" (default, 重构方案 §3.3) |
"kalman_3x3" | "none"; every joint uses its own real dt = t_capture - time of its last measurement (old One-Euro: one
global dt, NaN joints held FOREVER with 0.8x velocity decay); missing joints are held for at most max_hold_s and are
UNKNOWN (NaN) afterwards; a joint measured again after more than reset_gap_s is re-initialised (no smoothing across
the gap); the One-Euro cutoff uses the joint's speed norm |dx_hat| (rotation invariant; old: per-axis |dx|); the
floor prior z >= floor_z_m is optional and OFF by default (the old filter always clamped, which would hide negative
heights from the 重构方案 M2 floor check) and every clamped point is counted; the Kalman filter's own hold / output logic
is folded into the common hold rule; the spherical-bone and alpha-beta variants were not ported.

Temporal filter for golden-27 triangulated points (重构方案 §3.3, One Euro: low cutoff at rest, speed-adaptive).

Input   process(points (27, 3) m world W, valid (27,) bool, t_capture_s, covariance_m2 (27, 3, 3) | None):
        rows with valid=False are ignored (they may be NaN); valid rows must be finite. Covariance is used only by
        kalman_3x3 when use_triangulation_covariance is true.
Output  FilterResult: points_m (27, 3) (NaN = unknown), valid, fresh (measured this frame), held (valid & ~fresh),
        age_s (time since the joint's last measurement; 0 fresh, inf never), velocity_m_s (27, 3) the filter's
        internal velocity estimate (one_euro: low-passed raw derivative; kalman: state; none: NaN; diagnostics only),
        mode, n_floor_clamped.
Modes   one_euro   (Casiez et al. 2012, derivative of the RAW samples as in the authors' C++ reference):
                   dx = (x - x_prev_raw)/dt; dx_hat = LP(dx, fc_d); fc = fc_min + beta |dx_hat|; x_hat = LP(x, fc)
                   with LP alpha = 1 / (1 + 1 / (2 pi fc dt)).
        kalman_3x3 constant-velocity Kalman per joint, velocity decay tau, innovation-based manoeuvre inflation
                   (default sigma_obs 15 mm; the S2 covariance only on request - see config notes).
        none       pure pass-through: points as measured, no hold, no state.
Units / frames: metres, m/s, seconds, world W. Time base: t_capture_s (PTP s), strictly increasing (ValueError).
Failure behaviour: a joint never invents motion: no extrapolation, holds expire to NaN, gaps reset the state.
Verified by g1_teleop/tests/test_perc_core_filter.py: static noise reduction, 1 Hz motion lag, exact real-dt ramp lag
for irregular sampling and sparse joints, hold then NaN, gap reset, floor prior counting, Kalman port behaviour.
Measured 2026-11-11 (SIMULATION: synthetic rig, 60 Hz, iid pixel noise through the triangulator), default one_euro
(1.0 Hz, 64 s/m, 1 Hz): static noise -62 % at 1 px, -52 % at 2 px, only -46 % at 3 px (derivative noise lifts the
cutoff at rest); 1 Hz sway lag 16-17 ms (5 cm amplitude) / 6-7 ms (20 cm); kalman_3x3: static -29 %, lag 3-4 ms.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..config import load_config
from ..contracts.keypoints import NUM_KEYPOINTS
from .triangulation import check_section

FILTER_MODES = ("one_euro", "kalman_3x3", "none")
FILTER_KEYS = ("mode", "max_hold_s", "reset_gap_s", "floor_prior", "floor_z_m", "one_euro", "kalman_3x3")
ONE_EURO_KEYS = ("min_cutoff_hz", "beta_s_per_m", "derivative_cutoff_hz")
KALMAN_KEYS = ("accel_noise_m_s2", "pos_process_noise_m_s", "velocity_decay_tau_s", "maneuver_chi2_threshold",
               "maneuver_gain", "default_obs_sigma_m", "use_triangulation_covariance")


def smoothing_alpha(cutoff_hz, dt_s):
    """First-order low-pass coefficient alpha(fc, dt) = 1 / (1 + tau / dt), tau = 1 / (2 pi fc)."""
    tau = 1.0 / (2.0 * math.pi * np.asarray(cutoff_hz, dtype=np.float64))
    return 1.0 / (1.0 + tau / np.asarray(dt_s, dtype=np.float64))


@dataclass(frozen=True)
class FilterResult:
    points_m: np.ndarray        # (27, 3) NaN = unknown
    valid: np.ndarray           # (27,) finite rows
    fresh: np.ndarray           # (27,) measured this frame
    held: np.ndarray            # (27,) valid but not measured this frame (age <= max_hold_s)
    age_s: np.ndarray           # (27,) s since the last measurement (0 fresh, inf never)
    velocity_m_s: np.ndarray    # (27, 3) internal velocity estimate (diagnostics), NaN where unknown
    mode: str
    n_floor_clamped: int = 0


class _OneEuro:
    def __init__(self, min_cutoff_hz: float, beta_s_per_m: float, derivative_cutoff_hz: float) -> None:
        if not (min_cutoff_hz > 0.0 and derivative_cutoff_hz > 0.0 and beta_s_per_m >= 0.0):
            raise ValueError("one_euro: cutoffs must be positive and beta non-negative")
        self.fc_min = float(min_cutoff_hz)
        self.beta = float(beta_s_per_m)
        self.fc_d = float(derivative_cutoff_hz)
        self.reset()

    def reset(self) -> None:
        self.x_hat = np.full((NUM_KEYPOINTS, 3), np.nan)
        self.x_raw = np.full((NUM_KEYPOINTS, 3), np.nan)
        self.dx_hat = np.zeros((NUM_KEYPOINTS, 3))

    def init(self, idx: np.ndarray, x: np.ndarray, cov=None) -> None:
        self.x_hat[idx] = x[idx]
        self.x_raw[idx] = x[idx]
        self.dx_hat[idx] = 0.0

    def update(self, idx: np.ndarray, x: np.ndarray, dt: np.ndarray, cov=None) -> None:
        d = dt[idx][:, None]
        a_d = smoothing_alpha(self.fc_d, d)
        dx = (x[idx] - self.x_raw[idx]) / d
        self.dx_hat[idx] = a_d * dx + (1.0 - a_d) * self.dx_hat[idx]
        fc = self.fc_min + self.beta * np.linalg.norm(self.dx_hat[idx], axis=1, keepdims=True)
        a = smoothing_alpha(fc, d)
        self.x_hat[idx] = a * x[idx] + (1.0 - a) * self.x_hat[idx]
        self.x_raw[idx] = x[idx]

    @property
    def position(self) -> np.ndarray:
        return self.x_hat

    @property
    def velocity(self) -> np.ndarray:
        return self.dx_hat


class _Kalman3x3:
    """Port of AnisotropicKalmanFilter3D (6 states per joint: position + damped velocity, full 3x3 covariance)."""

    def __init__(self, accel_noise_m_s2: float, pos_process_noise_m_s: float, velocity_decay_tau_s: float,
                 maneuver_chi2_threshold: float, maneuver_gain: float, default_obs_sigma_m: float,
                 use_triangulation_covariance: bool) -> None:
        if accel_noise_m_s2 <= 0.0 or pos_process_noise_m_s < 0.0 or velocity_decay_tau_s <= 0.0:
            raise ValueError("kalman_3x3: process noise and velocity decay must be positive")
        if default_obs_sigma_m <= 0.0 or maneuver_chi2_threshold <= 0.0 or maneuver_gain < 0.0:
            raise ValueError("kalman_3x3: observation sigma / manoeuvre parameters out of range")
        self.sa2 = float(accel_noise_m_s2) ** 2
        self.sp2 = float(pos_process_noise_m_s) ** 2
        self.tau_v = float(velocity_decay_tau_s)
        self.chi2 = float(maneuver_chi2_threshold)
        self.gain = float(maneuver_gain)
        self.sigma_obs = float(default_obs_sigma_m)
        self.use_cov = bool(use_triangulation_covariance)
        self.reset()

    def reset(self) -> None:
        self._x = np.full((NUM_KEYPOINTS, 3), np.nan)
        self._v = np.zeros((NUM_KEYPOINTS, 3))
        self._P = np.zeros((NUM_KEYPOINTS, 6, 6))

    def _R(self, idx: np.ndarray, cov) -> np.ndarray:
        I3 = np.eye(3)
        R = np.broadcast_to((self.sigma_obs ** 2) * I3, (idx.size, 3, 3)).copy()
        if self.use_cov and cov is not None:
            c = np.asarray(cov, dtype=np.float64)[idx]
            ok = np.isfinite(c).all(axis=(1, 2))
            if np.any(ok):
                sym = 0.5 * (c[ok] + np.swapaxes(c[ok], -1, -2))
                w, v = np.linalg.eigh(sym)
                w = np.clip(w, 0.002 ** 2, 0.25 ** 2)          # numerical regularisation of the heuristic S2 cov
                R[ok] = (v * w[:, None, :]) @ np.swapaxes(v, -1, -2)
        return R

    def init(self, idx: np.ndarray, x: np.ndarray, cov=None) -> None:
        R = self._R(idx, cov)
        self._x[idx] = x[idx]
        self._v[idx] = 0.0
        self._P[idx] = 0.0
        self._P[idx, :3, :3] = R
        self._P[idx, 3:, 3:] = (1.5 ** 2) * np.eye(3)

    def update(self, idx: np.ndarray, x: np.ndarray, dt: np.ndarray, cov=None) -> None:
        I3 = np.eye(3)
        I6 = np.eye(6)
        R_u = self._R(idx, cov)
        dts = dt[idx]
        gm1 = np.exp(-dts / self.tau_v)
        eff = self.tau_v * (1.0 - gm1)
        x_pred = self._x[idx] + eff[:, None] * self._v[idx]
        v_pred = gm1[:, None] * self._v[idx]
        P_prev = self._P[idx]
        P00, P01, P11 = P_prev[:, :3, :3], P_prev[:, :3, 3:], P_prev[:, 3:, 3:]
        ed = eff[:, None, None]
        gm = gm1[:, None, None]
        d1 = dts[:, None, None]
        q_pp = (self.sa2 * d1 ** 3 / 3.0 + self.sp2 * d1) * I3
        q_pv = (self.sa2 * d1 ** 2 / 2.0) * I3
        q_vv = (self.sa2 * d1) * I3
        P_pred = np.empty_like(P_prev)
        P_pred[:, :3, :3] = P00 + ed * (P01 + np.swapaxes(P01, -1, -2)) + (ed * ed) * P11 + q_pp
        P_pred[:, :3, 3:] = gm * (P01 + ed * P11) + q_pv
        P_pred[:, 3:, :3] = np.swapaxes(P_pred[:, :3, 3:], -1, -2)
        P_pred[:, 3:, 3:] = (gm * gm) * P11 + q_vv

        innov = x[idx] - x_pred
        S0 = P_pred[:, :3, :3] + R_u
        _, ev = np.linalg.eigh(R_u)
        proj = np.einsum("nji,nj->ni", ev, innov)
        sk = np.einsum("nji,njk,nki->ni", ev, S0, ev)
        nis = proj * proj / np.maximum(sk, 1e-12)
        gains = np.where(nis > self.chi2, self.gain * (nis / self.chi2 - 1.0), 0.0)
        infl = np.any(gains > 0.0, axis=1)
        if np.any(infl):
            ds = np.einsum("nik,nk,njk->nij", ev[infl], gains[infl], ev[infl])
            di = d1[infl]
            P_pred[infl, :3, :3] += (self.sa2 * di ** 3 / 3.0 + self.sp2 * di) * ds
            qpv = (self.sa2 * di ** 2 / 2.0) * ds
            P_pred[infl, :3, 3:] += qpv
            P_pred[infl, 3:, :3] += qpv
            P_pred[infl, 3:, 3:] += (self.sa2 * di) * ds
            S0[infl] = P_pred[infl, :3, :3] + R_u[infl]
        K = np.swapaxes(np.linalg.solve(np.swapaxes(S0, -1, -2), np.swapaxes(P_pred[:, :, :3], -1, -2)), -1, -2)
        corr = np.einsum("nij,nj->ni", K, innov)
        self._x[idx] = x_pred + corr[:, :3]
        self._v[idx] = v_pred + corr[:, 3:]
        KH = np.zeros((idx.size, 6, 6))
        KH[:, :, :3] = K
        I_KH = I6 - KH
        P_upd = I_KH @ P_pred @ np.swapaxes(I_KH, -1, -2) + K @ R_u @ np.swapaxes(K, -1, -2)
        self._P[idx] = 0.5 * (P_upd + np.swapaxes(P_upd, -1, -2))

    @property
    def position(self) -> np.ndarray:
        return self._x

    @property
    def velocity(self) -> np.ndarray:
        return self._v


class TemporalFilter3D:
    """Causal per-joint temporal filter with explicit hold / unknown semantics (see module docstring)."""

    def __init__(self, cfg: dict | None = None, *, mode: str | None = None) -> None:
        c = dict(load_config("perception_3d")["temporal_filter"] if cfg is None else cfg)
        check_section(c, FILTER_KEYS, "temporal_filter")
        self.mode = str(c["mode"] if mode is None else mode)
        if self.mode not in FILTER_MODES:
            raise ValueError(f"temporal filter mode {self.mode!r} not in {FILTER_MODES}")
        self.max_hold_s = float(c["max_hold_s"])
        self.reset_gap_s = float(c["reset_gap_s"])
        if not (0.0 <= self.max_hold_s and self.reset_gap_s > 0.0):
            raise ValueError("max_hold_s must be >= 0 and reset_gap_s > 0")
        self.floor_prior = str(c["floor_prior"])
        if self.floor_prior not in ("off", "clamp"):
            raise ValueError("floor_prior must be 'off' or 'clamp'")
        self.floor_z_m = float(c["floor_z_m"])
        oe = dict(c["one_euro"])
        kf = dict(c["kalman_3x3"])
        check_section(oe, ONE_EURO_KEYS, "temporal_filter.one_euro")
        check_section(kf, KALMAN_KEYS, "temporal_filter.kalman_3x3")
        self._impl = None
        if self.mode == "one_euro":
            self._impl = _OneEuro(**{k: float(oe[k]) for k in ONE_EURO_KEYS})
        elif self.mode == "kalman_3x3":
            self._impl = _Kalman3x3(**{k: kf[k] for k in KALMAN_KEYS})
        self.reset()

    def reset(self) -> None:
        if self._impl is not None:
            self._impl.reset()
        self._t_meas = np.full(NUM_KEYPOINTS, np.nan)
        self._t_last: float | None = None

    def process(self, points: np.ndarray, valid: np.ndarray, t_capture_s: float,
                covariance_m2: np.ndarray | None = None) -> FilterResult:
        x = np.asarray(points, dtype=np.float64)
        fresh = np.asarray(valid, dtype=bool)
        t = float(t_capture_s)
        if x.shape != (NUM_KEYPOINTS, 3) or fresh.shape != (NUM_KEYPOINTS,):
            raise ValueError(f"expected points (27, 3) and valid (27,), got {x.shape} / {fresh.shape}")
        if not math.isfinite(t):
            raise ValueError("t_capture_s must be finite")
        if self._t_last is not None and not t > self._t_last:
            raise ValueError(f"t_capture_s must strictly increase ({t} after {self._t_last}); call reset()")
        if np.any(fresh & ~np.all(np.isfinite(x), axis=1)):
            raise ValueError("a valid input point must be finite")
        if covariance_m2 is not None and np.asarray(covariance_m2).shape != (NUM_KEYPOINTS, 3, 3):
            raise ValueError("covariance_m2 must be (27, 3, 3)")
        self._t_last = t

        if self._impl is None:                                   # "none": pure pass-through, no hold
            out = np.where(fresh[:, None], x, np.nan)
            age = np.where(fresh, 0.0, np.inf)
            return self._finish(out, fresh, fresh, age, np.full((NUM_KEYPOINTS, 3), np.nan))

        dt = t - self._t_meas                                    # NaN where never measured
        with np.errstate(invalid="ignore"):
            reinit = fresh & ~(np.isfinite(dt) & (dt <= self.reset_gap_s))
        upd = fresh & ~reinit
        if np.any(reinit):
            self._impl.init(np.flatnonzero(reinit), x, covariance_m2)
        if np.any(upd):
            self._impl.update(np.flatnonzero(upd), x, dt, covariance_m2)
        self._t_meas[fresh] = t

        seen = np.isfinite(self._t_meas)
        age = np.full(NUM_KEYPOINTS, np.inf)
        age[seen] = t - self._t_meas[seen]
        avail = seen & (age <= self.max_hold_s)
        out = np.full((NUM_KEYPOINTS, 3), np.nan)
        vel = np.full((NUM_KEYPOINTS, 3), np.nan)
        out[avail] = self._impl.position[avail]
        vel[avail] = self._impl.velocity[avail]
        return self._finish(out, avail, fresh, age, vel)

    def _finish(self, out, avail, fresh, age, vel) -> FilterResult:
        n_clamped = 0
        if self.floor_prior == "clamp":
            below = avail & (out[:, 2] < self.floor_z_m)
            n_clamped = int(np.count_nonzero(below))
            out[below, 2] = self.floor_z_m
        avail = avail & np.all(np.isfinite(out), axis=1)
        return FilterResult(points_m=out, valid=avail, fresh=fresh & avail, held=avail & ~fresh, age_s=age,
                            velocity_m_s=vel, mode=self.mode, n_floor_clamped=n_clamped)
