"""Route 1 opt-in retargeter: GMR + 3x3 Anisotropic 2-View Leg MHE + Pelvis 6D SE(3) MHE
+ Bent-Triangle Knee Target + Unobserved-Yaw Foot Leveling (`gmr_mhe`, Scheme 1+2 v3_bent_knee).

Module contract:
  Inputs:
    - `Skeleton3D` (world frame W, metres, camera PTP `t_capture_s`, optional `covariance_m2` (27, 3, 3) m^2).
    - Config: `configs/retarget_gmr_mhe.json` (extends `configs/retarget_gmr.json`).
  Outputs:
    - `RobotReference` (`source="gmr_mhe"`, 29-DoF SDK joint order, world W, camera PTP `t_capture_s`, zero
      lookahead delay — MHE returns only the newest slot `q_{N-1}`).
  Key geometric & robustness guarantees:
    1. Operator calibration, trunk (hips/shoulders), arms, and foot 6D orientation remain strictly >=3 views.
    2. Leg joints (left/right knee and ankle) with 2 supporting views that pass `gate_two_view_legs` enter
       the N=8 DAQP leg MHE with 3x3 directional stiffness from `covariance_m2` + Cauchy IRLS rather than
       freezing the whole leg.
    3. Bent-triangle knee target (`exact_gmr_bent_knee_vec`) places the knee reference on the actual bent G1
       rigid-link triangle implied by `leg_reach_scale`, preventing the -2.1 deg backward knee pull seen when
       2-view foot stiffness softens along the camera depth ray.
    4. When foot 6D orientation is unobserved (<3 views on toes/heel), sole tilt (world X/Y) keeps full
       stiffness (`w_rot`) to prevent tripping while unobserved world-Z foot yaw softens to `w_yaw_unobs`.
    5. Causal SE(3) `Pelvis6dMheSolver` suppresses single-frame Gram-Schmidt pelvis spikes without adding lag
       to constant-rate turning; a 5-frame quadratic recovery ramp prevents snaps after full leg occlusions.
  Failure behavior:
    - Non-monotonic or non-finite `t_capture_s` raises `ValueError`.
    - `LOST`, rejected frames, or leg occlusions exceeding `leg_occlusion_relax.timeout_s` emit a clean
      `no_valid_reference` hold (never invented motion).
    - Missing `covariance_m2` degrades gracefully to conservative isotropic uncertainty (`sigma = 0.04 m`).
  Verification:
    - Unit tests: `g1_teleop/tests/test_anisotropic_mhe_routes.py`.
    - Closed-loop MuJoCo simulation report: `g1_teleop/reports/2026-11-22-two-view-leg-mhe-routes.md`
      (SIMULATION ONLY; not a real-robot validation).
"""
from __future__ import annotations

from collections import deque
import copy
import math
import time

import mink
import mujoco
import numpy as np
import qpsolvers
from scipy.spatial.transform import Rotation

from ..config import load_config
from ..contracts.conventions import (
    matrix_from_quat_wxyz, quat_wxyz_from_matrix, quat_wxyz_from_rotation, rotation_from_quat_wxyz,
)
from ..contracts.keypoints import KP
from ..contracts.messages import BodyFrames, BodyPose, N_JOINTS, RobotReference, Skeleton3D
from .anisotropic_mhe import Pelvis6dMheSolver, anisotropic_weight_and_prec, gate_two_view_legs
from .body_frames import deep_update, rotation_matrix
from .gmr_backend import (
    GmrRetargeter, GmrStepDiagnostics, HUMAN_BODIES, LIMB_JOINTS, LIMBS, SIDES, _unit,
)


def resolve_gmr_mhe_config(cfg: dict | None = None) -> tuple[dict, dict, dict]:
    """Load `retarget_gmr_mhe.json` and return `(base_gmr_cfg, mhe_cfg, pelvis_mhe_cfg)`."""
    raw = copy.deepcopy(load_config("retarget_gmr_mhe") if cfg is None else cfg)
    base_name = str(raw.get("base_config", "retarget_gmr"))
    base = copy.deepcopy(load_config(base_name))
    # Merge any direct overrides (excluding metadata / mhe subblocks) onto base GMR config
    reserved = {"schema_version", "source", "notes", "base_config", "mhe", "pelvis_mhe"}
    overrides = {k: v for k, v in raw.items() if k not in reserved}
    if overrides:
        base = deep_update(base, overrides)
    base.setdefault("two_view_bridge", {})["enabled"] = False
    mhe_cfg = dict(raw.get("mhe") or {})
    pelvis_cfg = dict(raw.get("pelvis_mhe") or {})
    return base, mhe_cfg, pelvis_cfg


def exact_gmr_bent_knee_vec(
    u1: np.ndarray,
    u2: np.ndarray,
    L_th: float,
    L_sh: float,
    reach_scale: float,
    pelvis_fwd_x: np.ndarray,
) -> np.ndarray:
    """Compute the rigid-link knee vector `v_th_bent` (|v_th_bent| = L_th) of the G1 leg triangle reaching
    GMR's scaled hip-to-ankle vector `v_reach = reach_scale * (L_th * u1 + L_sh * u2)`.

    Blends the human thigh-shank plane normal smoothly toward pelvis +X when the human leg is nearly straight
    so the knee hinge bends anatomically forward without singular plane flips.
    """
    v_reach = float(reach_scale) * (float(L_th) * u1 + float(L_sh) * u2)
    d_raw = float(np.linalg.norm(v_reach))
    d_max = float(L_th) + float(L_sh) - 1e-4
    d_min = abs(float(L_th) - float(L_sh)) + 1e-2
    d = min(max(d_raw, d_min), d_max)
    e_r = v_reach / max(d_raw, 1e-9)

    a = (L_th * L_th + d * d - L_sh * L_sh) / (2.0 * d)
    h = math.sqrt(max(0.0, L_th * L_th - a * a))

    perp_h = u1 - float(np.dot(u1, e_r)) * e_r
    n_h = float(np.linalg.norm(perp_h))
    perp_p = pelvis_fwd_x - float(np.dot(pelvis_fwd_x, e_r)) * e_r
    n_p = float(np.linalg.norm(perp_p))
    e_p = (perp_p / n_p) if n_p > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if n_h > 0.08:
        e_perp = perp_h / n_h
    elif n_h > 0.015:
        w = (n_h - 0.015) / (0.08 - 0.015)
        v_mix = w * (perp_h / n_h) + (1.0 - w) * e_p
        nv = float(np.linalg.norm(v_mix))
        e_perp = (v_mix / nv) if nv > 1e-6 else e_p
    else:
        e_perp = e_p

    return a * e_r + h * e_perp


class AnisoLegMheSolver:
    """Causal N-frame sliding-window MHE (SQP-RTI + DAQP) for one 6-DoF G1 leg.

    Combines:
      - Bent-triangle thigh vector residual `(p_knee - p_hip) -> v_th` + 3x3 anisotropic foot pos + Cauchy IRLS;
      - Yaw-free sole leveling when foot orientation is unobserved (`ori_held=True`);
      - Singularity-aware 2nd-order joint acceleration smoothness near straight knee;
      - Exact MuJoCo joint bounds (`lo`, `hi`, incl. `knee_min_rad >= 0`) and per-frame velocity box.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        side: str,
        knee_body: str,
        foot_body: str,
        hip_off_in_pelvis: np.ndarray,
        q_stance_leg: np.ndarray,
        lo_leg: np.ndarray,
        hi_leg: np.ndarray,
        *,
        horizon: int = 8,
        w_rot: float = 2500.0,
        w_yaw_unobs: float = 40.0,
        w_posture: float = 0.05,
        w_arrival: float = 5.0,
        w_accel: float = 6.0e-4,
        w_vel: float = 3.0e-2,
        straight_knee_rad: float = 0.45,
        straight_knee_boost: float = 3.0,
        cauchy_c: float = 4.0,
        rti_iters: int = 2,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.side = side
        self.pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.knee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, knee_body)
        self.foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, foot_body)
        self.hip_off = np.asarray(hip_off_in_pelvis, dtype=np.float64).copy()
        jnames = [f"{side}_{j}_joint" for j in LIMB_JOINTS["leg"]]
        jids = [model.joint(n).id for n in jnames]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids], dtype=np.int64)
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids], dtype=np.int64)
        self.q_stance = np.asarray(q_stance_leg, dtype=np.float64).copy()
        self.lo = np.asarray(lo_leg, dtype=np.float64).copy()
        self.hi = np.asarray(hi_leg, dtype=np.float64).copy()
        self.horizon = int(horizon)
        self.w_rot = float(w_rot)
        self.w_yaw_unobs = float(w_yaw_unobs)
        self.w_posture = float(w_posture)
        self.w_arrival = float(w_arrival)
        self.w_accel = float(w_accel)
        self.w_vel = float(w_vel)
        self.straight_knee_rad = float(straight_knee_rad)
        self.straight_knee_boost = float(straight_knee_boost)
        self.cauchy_c2 = float(cauchy_c) ** 2
        self.rti_iters = int(rti_iters)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self._win: deque[dict] = deque(maxlen=self.horizon)
        self._Q_warm: np.ndarray | None = None

    def push_and_solve(
        self,
        q_full_base: np.ndarray,
        t_s: float,
        v_th: np.ndarray | None,
        W_th: np.ndarray | None,
        Om_th: np.ndarray | None,
        y_foot: np.ndarray | None,
        W_foot: np.ndarray | None,
        Om_foot: np.ndarray | None,
        R_foot_des: np.ndarray | None,
        w_rot_scale: float,
        foot_ori_held: bool,
        v_max_leg: np.ndarray | None,
        q_leg_prev_out: np.ndarray | None,
        dt_step: float,
    ) -> np.ndarray:
        frame = {
            "q_base": q_full_base.copy(),
            "t_s": float(t_s),
            "v_th": None if v_th is None else np.asarray(v_th, dtype=np.float64).copy(),
            "W_th": None if W_th is None else np.asarray(W_th, dtype=np.float64).copy(),
            "Om_th": None if Om_th is None else np.asarray(Om_th, dtype=np.float64).copy(),
            "y_foot": None if y_foot is None else np.asarray(y_foot, dtype=np.float64).copy(),
            "Wf": None if W_foot is None else np.asarray(W_foot, dtype=np.float64).copy(),
            "Omf": None if Om_foot is None else np.asarray(Om_foot, dtype=np.float64).copy(),
            "R_foot": None if R_foot_des is None else np.asarray(R_foot_des, dtype=np.float64).copy(),
            "wr": float(w_rot_scale),
            "ori_held": bool(foot_ori_held),
        }
        self._win.append(frame)
        N = len(self._win)
        q_init_new = np.clip(q_full_base[self.qadr], self.lo, self.hi)

        if self._Q_warm is None:
            Q = np.tile(q_init_new, (N, 1))
            q_arr = q_init_new.copy()
        elif self._Q_warm.shape[0] < self.horizon:
            Q = np.vstack([self._Q_warm, q_init_new[None, :]])
            q_arr = self._Q_warm[0].copy()
        else:
            Q = np.vstack([self._Q_warm[1:], self._Q_warm[-1:]])
            q_arr = self._Q_warm[1].copy()

        ts = [f["t_s"] for f in self._win]
        dts = [max(0.005, min(ts[k + 1] - ts[k], 0.1)) for k in range(N - 1)]
        nvar = 6 * N
        I6 = np.eye(6, dtype=np.float64)

        lb_abs = np.tile(self.lo, N)
        ub_abs = np.tile(self.hi, N)
        if v_max_leg is not None and q_leg_prev_out is not None and dt_step > 0.0:
            hw = v_max_leg * dt_step
            sl_last = slice(6 * (N - 1), 6 * N)
            lb_abs[sl_last] = np.maximum(lb_abs[sl_last], q_leg_prev_out - hw)
            ub_abs[sl_last] = np.minimum(ub_abs[sl_last], q_leg_prev_out + hw)
            mid = np.clip(q_leg_prev_out, self.lo, self.hi)
            bad = lb_abs[sl_last] > ub_abs[sl_last]
            if np.any(bad):
                lb_abs[sl_last][bad] = mid[bad]
                ub_abs[sl_last][bad] = mid[bad]

        for _ in range(self.rti_iters):
            q_flat = Q.reshape(-1)
            H = np.zeros((nvar, nvar), dtype=np.float64)
            for k in range(N - 1):
                wv = self.w_vel / (dts[k] ** 2)
                sl0, sl1 = slice(6 * k, 6 * k + 6), slice(6 * (k + 1), 6 * (k + 1) + 6)
                H[sl0, sl0] += wv * I6
                H[sl1, sl1] += wv * I6
                H[sl0, sl1] -= wv * I6
                H[sl1, sl0] -= wv * I6
            for k in range(1, N - 1):
                dt_m = 0.5 * (dts[k - 1] + dts[k])
                qk = float(Q[k, 3])
                straight = max(0.0, min(1.0, (self.straight_knee_rad - qk) / 0.30))
                boost = 1.0 + self.straight_knee_boost * (straight ** 2)
                w_diag = np.array([boost, 1.0, 1.0, boost, boost, 1.0], dtype=np.float64) * (self.w_accel / (dt_m ** 4))
                W_a = np.diag(w_diag)
                coeffs = ((k - 1, 1.0), (k, -2.0), (k + 1, 1.0))
                for ia, ca in coeffs:
                    sla = slice(6 * ia, 6 * ia + 6)
                    for ib, cb in coeffs:
                        slb = slice(6 * ib, 6 * ib + 6)
                        H[sla, slb] += (ca * cb) * W_a

            g = H @ q_flat
            H[:6, :6] += self.w_arrival * I6
            g[:6] += self.w_arrival * (Q[0] - q_arr)

            for k, fr in enumerate(self._win):
                sl = slice(6 * k, 6 * k + 6)
                has_obs = (fr["Wf"] is not None) or (fr["W_th"] is not None)
                wp = self.w_posture if has_obs else (self.w_posture * 8.0)
                H[sl, sl] += wp * I6
                g[sl] += wp * (Q[k] - self.q_stance)

                self.data.qpos[:] = fr["q_base"]
                self.data.qpos[self.qadr] = Q[k]
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)

                if fr["v_th"] is not None and fr["W_th"] is not None:
                    p_pel = self.data.xpos[self.pelvis_bid]
                    R_pel = self.data.xmat[self.pelvis_bid].reshape(3, 3)
                    p_hip = p_pel + R_pel @ self.hip_off
                    p_kn = self.data.xpos[self.knee_bid]
                    mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, p_kn, self.knee_bid)
                    Jk = self._jacp[:, self.dadr]
                    r_th = (p_kn - p_hip) - fr["v_th"]
                    d2 = float(r_th @ (fr["Om_th"] @ r_th))
                    rw = 1.0 / (1.0 + d2 / self.cauchy_c2)
                    W_eff = rw * fr["W_th"]
                    H[sl, sl] += Jk.T @ W_eff @ Jk
                    g[sl] += Jk.T @ (W_eff @ r_th)

                if (fr["y_foot"] is not None and fr["Wf"] is not None) or (fr["R_foot"] is not None and fr["wr"] > 0.0):
                    mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr,
                                  self.data.xpos[self.foot_bid], self.foot_bid)
                    if fr["y_foot"] is not None and fr["Wf"] is not None:
                        Jp = self._jacp[:, self.dadr]
                        rf = self.data.xpos[self.foot_bid] - fr["y_foot"]
                        d2 = float(rf @ (fr["Omf"] @ rf))
                        rw = 1.0 / (1.0 + d2 / self.cauchy_c2)
                        W_eff = rw * fr["Wf"]
                        H[sl, sl] += Jp.T @ W_eff @ Jp
                        g[sl] += Jp.T @ (W_eff @ rf)
                    if fr["R_foot"] is not None and fr["wr"] > 0.0:
                        Jr = self._jacr[:, self.dadr]
                        R_cur = self.data.xmat[self.foot_bid].reshape(3, 3)
                        err_w = Rotation.from_matrix(R_cur @ fr["R_foot"].T).as_rotvec()
                        w_tilt = self.w_rot * fr["wr"]
                        if fr["ori_held"]:
                            w_rvec = np.array([w_tilt, w_tilt, self.w_yaw_unobs * fr["wr"]], dtype=np.float64)
                            H[sl, sl] += Jr.T @ (w_rvec[:, None] * Jr)
                            g[sl] += Jr.T @ (w_rvec * err_w)
                        else:
                            H[sl, sl] += w_tilt * (Jr.T @ Jr)
                            g[sl] += w_tilt * (Jr.T @ err_w)

            H = 0.5 * (H + H.T) + 1e-3 * np.eye(nvar, dtype=np.float64)
            dq = qpsolvers.solve_qp(H, g, lb=lb_abs - q_flat, ub=ub_abs - q_flat, solver="daqp")
            if dq is None or not np.all(np.isfinite(dq)):
                break
            Q = np.clip((q_flat + dq).reshape(N, 6), lb_abs.reshape(N, 6), ub_abs.reshape(N, 6))
            if float(np.linalg.norm(dq)) < 1e-4:
                break

        self._Q_warm = Q.copy()
        return Q[-1].copy()


class GmrMheRetargeter(GmrRetargeter):
    """Route 1 opt-in GMR retargeter with 3x3 anisotropic 2-view leg MHE & causal Pelvis 6D MHE."""

    name = "gmr_mhe"

    def __init__(self, cfg: dict | None = None, **kwargs) -> None:
        base_cfg, mhe_cfg, pel_cfg = resolve_gmr_mhe_config(cfg)
        self.mhe_cfg = mhe_cfg
        self.horizon = int(mhe_cfg.get("horizon", 8))
        self.recovery_ramp_frames = int(mhe_cfg.get("recovery_ramp_frames", 5))
        self.w_thigh_base = float(mhe_cfg.get("w_thigh_base", 100.0))
        self.w_foot_pos = float(mhe_cfg.get("w_foot_pos", 10000.0))
        self.sigma_ref_m = float(mhe_cfg.get("sigma_ref_m", 0.020))
        self.cov_alpha_34v = float(mhe_cfg.get("cov_alpha_34v", 1.0))
        self.cov_alpha_2v = float(mhe_cfg.get("cov_alpha_2v", 1.5))
        self.max_2v_reproj_px = float(mhe_cfg.get("max_2v_reproj_px", 10.0))
        self.bone_tol_ratio = float(mhe_cfg.get("bone_tol_ratio", 0.18))
        self.max_min_eig_std_m = float(mhe_cfg.get("max_min_eig_std_m", 0.08))
        self._cov_override: np.ndarray | None = None
        self._pelvis_mhe = Pelvis6dMheSolver(
            horizon=int(pel_cfg.get("horizon", self.horizon)),
            w_pos=float(pel_cfg.get("w_pos", 4000.0)),
            w_rot=float(pel_cfg.get("w_rot", 1200.0)),
            w_pos_acc=float(pel_cfg.get("w_pos_acc", 2.0e-3)),
            w_rot_acc=float(pel_cfg.get("w_rot_acc", 1.2e-3)),
            w_pos_vel=float(pel_cfg.get("w_pos_vel", 5.0e-2)),
            w_rot_vel=float(pel_cfg.get("w_rot_vel", 2.0e-2)),
            w_arr_pos=float(pel_cfg.get("w_arr_pos", 200.0)),
            w_arr_rot=float(pel_cfg.get("w_arr_rot", 100.0)),
            cauchy_pos_m=float(pel_cfg.get("cauchy_pos_m", 0.035)),
            cauchy_rot_deg=float(pel_cfg.get("cauchy_rot_deg", 8.0)),
            iters=int(pel_cfg.get("iters", 2)),
            reset_gap_s=float(pel_cfg.get("reset_gap_s", 0.25)),
        )
        self._leg_was_missing = {s: False for s in SIDES}
        self._leg_recover_cnt = {s: self.recovery_ramp_frames for s in SIDES}
        super().__init__(base_cfg, **kwargs)
        self.two_view_bridge_enabled = False

        self._leg_mhe: dict[str, AnisoLegMheSolver] = {}
        for side in SIDES:
            jidx = self._limb_joint_idx[f"{side}_leg"]
            lo_l = self.lo[jidx].copy()
            hi_l = self.hi[jidx].copy()
            if self.knee_limit is not None:
                lo_l[3] = max(lo_l[3], float(self.cfg.get("knee_min_rad", 0.0)))
            self._leg_mhe[side] = AnisoLegMheSolver(
                self.model,
                side,
                knee_body=f"{side}_knee_link",
                foot_body=self._foot_link[side],
                hip_off_in_pelvis=self.geom.hip_off[side],
                q_stance_leg=self.posture_q[jidx],
                lo_leg=lo_l,
                hi_leg=hi_l,
                horizon=self.horizon,
                w_rot=float(mhe_cfg.get("w_rot", 2500.0)),
                w_yaw_unobs=float(mhe_cfg.get("w_yaw_unobs", 40.0)),
                w_posture=float(mhe_cfg.get("w_posture", 0.05)),
                w_arrival=float(mhe_cfg.get("w_arrival", 5.0)),
                w_accel=float(mhe_cfg.get("w_accel", 6.0e-4)),
                w_vel=float(mhe_cfg.get("w_vel", 3.0e-2)),
                straight_knee_rad=float(mhe_cfg.get("straight_knee_rad", 0.45)),
                straight_knee_boost=float(mhe_cfg.get("straight_knee_boost", 3.0)),
                cauchy_c=float(mhe_cfg.get("cauchy_c", 4.0)),
                rti_iters=int(mhe_cfg.get("rti_iters", 2)),
            )

    def _reset_ik_state(self) -> None:
        super()._reset_ik_state()
        if hasattr(self, "_pelvis_mhe"):
            self._pelvis_mhe.reset()
        if hasattr(self, "_leg_mhe"):
            for solver in self._leg_mhe.values():
                solver.reset()
        self._leg_was_missing = {s: False for s in SIDES}
        self._leg_recover_cnt = {s: self.recovery_ramp_frames for s in SIDES}

    def step_with_cov(self, skeleton: Skeleton3D, cov_m2: np.ndarray | None = None) -> RobotReference:
        """Step with an explicit external `(27, 3, 3)` covariance array (for logs without `skeleton.covariance_m2`)."""
        self._cov_override = cov_m2
        try:
            return self.step(skeleton)
        finally:
            self._cov_override = None

    def step(self, skeleton: Skeleton3D) -> RobotReference:
        t0 = time.perf_counter()
        t_s = float(skeleton.t_capture_s)
        if not math.isfinite(t_s) or (self._t_prev is not None and not t_s > self._t_prev):
            raise ValueError("t_capture_s must be finite and strictly increasing")
        dt_step = 0.02 if self._t_solve is None else max(1e-3, min(t_s - self._t_solve, 0.1))
        self._t_prev = t_s

        cov = skeleton.covariance_m2 if self._cov_override is None else self._cov_override

        # 1. Calibration strictly on raw >=3-view skeleton (never upgraded with 2-view points)
        obs = self.calibration.observe(skeleton)
        is_2v_kp, used_2v = gate_two_view_legs(
            skeleton,
            self.calibration.result,
            calibrated=(self.calibration.state == "calibrated"),
            min_views=self.min_views,
            max_reproj_px=self.max_2v_reproj_px,
            bone_tol_ratio=self.bone_tol_ratio,
            max_min_eig_std_m=self.max_min_eig_std_m,
            cov_m2=cov,
        )
        is_2v = {
            f"{s}_{b}": bool(is_2v_kp[KP[f"{s}_{'knee' if b == 'knee' else 'ankle'}"]])
            for s in SIDES for b in ("knee", "foot")
        }
        if used_2v:
            nv_mod = np.asarray(skeleton.n_views, dtype=np.int64).copy()
            nv_mod[is_2v_kp] = self.min_views
            sk_in = Skeleton3D(
                seq=skeleton.seq, t_capture_s=skeleton.t_capture_s, points_m=skeleton.points_m,
                valid=skeleton.valid, n_views=nv_mod, reproj_px=skeleton.reproj_px,
                tracking_state=skeleton.tracking_state, filtered=skeleton.filtered, backend=skeleton.backend,
            )
        else:
            sk_in = skeleton

        diag = GmrStepDiagnostics(calibration_state=obs.state, calibration=obs, two_view_bridged=used_2v)
        if obs.recalibrated is not None:
            self._reset_ik_state()
        sk = self._motion_skeleton(sk_in)
        frames, frame_reasons = self.frames_builder.build_with_reasons(sk)
        diag.body_frames, diag.body_frame_reasons = frames, frame_reasons
        p = sk.points_m

        if not obs.calibrated or obs.just_calibrated:
            lh, rh = p[KP["left_hip"]], p[KP["right_hip"]]
            if np.all(np.isfinite(p[[KP["left_hip"], KP["right_hip"], KP["left_shoulder"], KP["right_shoulder"]]])):
                lat = lh - rh
                self._yaw = float(math.atan2(lat[1], lat[0]) - math.pi / 2)
            q = self._stance_q(self._yaw)
            self.core.configuration.update(q)
            self._q_out = self._q_stance = q
            self._t_calib_end = t_s
            self._t_solve = t_s
            self._ref_for_dq = (t_s, q.copy())
            self._dq_ema = None
            self._pelvis_mhe.reset()
            for solver in self._leg_mhe.values():
                solver.reset()
            if obs.just_calibrated:
                self._scale_info = self._calibrate_scales()
            diag.status, diag.held_groups, diag.reasons = "calibrating", ("calibration",), obs.reasons
            diag.scale = self._scale_info
            diag.total_ms = 1e3 * (time.perf_counter() - t0)
            self.last_diagnostics = diag
            return self._reference(skeleton, q, np.zeros(6 + N_JOINTS), "calibrating")

        diag.scale = self._scale_info
        if skeleton.tracking_state == "LOST":
            return self._hold(skeleton, diag, t0, "skeleton_lost")
        if not obs.frame_accepted:
            return self._hold(skeleton, diag, t0, *obs.reasons)
        Rp = rotation_matrix(frames.poses["pelvis"])
        Rt = rotation_matrix(frames.poses["torso"])
        if Rp is None or Rt is None or not np.all(np.isfinite(frames.poses["pelvis"].position_m)):
            return self._hold(skeleton, diag, t0, "trunk_frames_unknown")
        if self._origin_xy is None:
            self._origin_xy = np.asarray(frames.poses["pelvis"].position_m[:2], dtype=np.float64).copy()

        # 2. Causal Pelvis 6D SE(3) MHE smoothing before target construction
        p_sm, Rp_sm = self._pelvis_mhe.push_and_solve(frames.poses["pelvis"].position_m, Rp, t_s)
        poses = dict(frames.poses)
        old_pp = poses["pelvis"]
        poses["pelvis"] = BodyPose(
            position_m=p_sm,
            quat_wxyz=quat_wxyz_from_matrix(Rp_sm),
            position_quality=old_pp.position_quality,
            orientation_quality=old_pp.orientation_quality,
            free_axis=old_pp.free_axis,
            assumption=old_pp.assumption,
        )
        frames = BodyFrames(frames.seq, frames.t_capture_s, poses)
        Rp = Rp_sm

        t1 = time.perf_counter()
        data = self._scaled_data(p, frames, Rp, Rt, hold_root_z=False)
        held: list[str] = []
        extra = []
        rejected: list[str] = []
        if self.arm_gate is not None:
            gate = self.arm_gate.inspect(p, self.calibration.result)
            diag.arm_gate = gate
            rejected = [s for s in SIDES if gate[s]["reasons"]]
            for s in rejected:
                data.pop(f"{s}_elbow", None)
                data.pop(f"{s}_hand", None)
        diag.arm_rejected = tuple(rejected)

        for limb in ("left_arm", "right_arm"):
            members = LIMBS[limb]
            if not all(m in data for m in members):
                held.append(limb)
                for m in members:
                    data.pop(m, None)
                extra.append(self.limb_freeze[limb])

        # 3. Leg occlusion timeout + 5-frame quadratic recovery ramp
        leg_ramp: dict[str, float] = {}
        for side in SIDES:
            limb = f"{side}_leg"
            leg_present = (f"{side}_foot" in data) and (f"{side}_knee" in data)
            if not leg_present:
                held.append(limb)
                self._leg_was_missing[side] = True
                self._leg_recover_cnt[side] = 0
                leg_ramp[side] = 0.0
                if self._leg_missing_t0[limb] is None:
                    self._leg_missing_t0[limb] = t_s
                if t_s - self._leg_missing_t0[limb] > self.leg_relax_timeout_s:
                    diag.held_groups = tuple(held)
                    return self._hold(skeleton, diag, t0, f"{limb}_hold_timeout")
            else:
                self._leg_missing_t0[limb] = None
                if self._leg_was_missing[side]:
                    self._leg_recover_cnt[side] += 1
                    frac = min(1.0, self._leg_recover_cnt[side] / max(self.recovery_ramp_frames, 1))
                    leg_ramp[side] = frac * frac
                    if self._leg_recover_cnt[side] >= self.recovery_ramp_frames:
                        self._leg_was_missing[side] = False
                else:
                    leg_ramp[side] = 1.0

        # 4. Whole-body GMR solve (pelvis, torso, arms, initial leg state)
        if self.posture_task is not None:
            self.posture_task.set_cost(self._base_posture_cost.copy())
        if self.elbow_task is not None:
            cost = np.zeros(self.model.nv)
            tgt = self.core.configuration.q.copy()
            for s in SIDES:
                if f"{s}_elbow" not in data or f"{s}_hand" not in data:
                    continue
                u3 = _unit(p[KP[f"{s}_elbow"]] - p[KP[f"{s}_shoulder"]])
                u4 = _unit(p[KP[f"{s}_wrist"]] - p[KP[f"{s}_elbow"]])
                if u3 is None or u4 is None:
                    continue
                bend = math.acos(float(np.clip(np.dot(u3, u4), -1.0, 1.0)))
                qa, da, si = self._elbow_adr[s]
                tgt[qa] = float(np.clip(self.elbow_straight_rad[s] - bend, self.lo[si], self.hi[si]))
                cost[da] = self.elbow_angle_cost
            self.elbow_task.set_cost(cost)
            self.elbow_task.set_target(tgt)
        if self.swivel_hold_sin is not None:
            lo, hi = self.swivel_hold_sin
            for s in SIDES:
                if f"{s}_elbow" not in data or f"{s}_hand" not in data:
                    continue
                u3 = _unit(p[KP[f"{s}_elbow"]] - p[KP[f"{s}_shoulder"]])
                u4 = _unit(p[KP[f"{s}_wrist"]] - p[KP[f"{s}_elbow"]])
                if u3 is None or u4 is None:
                    continue
                sin_b = float(np.linalg.norm(np.cross(u3, u4)))
                if self._swivel_held[s] is None and sin_b < lo:
                    self._swivel_held[s] = float(self.core.configuration.q[self._yaw_adr[s]])
                elif self._swivel_held[s] is not None and sin_b >= hi:
                    self._swivel_held[s] = None
                if self._swivel_held[s] is not None:
                    hold_q = np.zeros(self.model.nq)
                    hold_q[self._yaw_adr[s]] = self._swivel_held[s]
                    self._swivel_limit[s].set_box(hold_q, 0.0)
                    extra.append(self._swivel_limit[s])
                    held.append(f"{s}_swivel_hold")
        for n in ("left_foot", "right_foot", "left_hand", "right_hand"):
            if n in data and frames.poses[n].quat_wxyz is None:
                held.append(f"{n}_orientation_unknown")
        rot_scale = {}
        for n in HUMAN_BODIES:
            if n in self._foot_orientation_held:
                q_qual = self.foot_hold_quality if self.quality_scaling else 1.0
            else:
                q_qual = float(frames.poses[n].orientation_quality) if self.quality_scaling else 1.0
            rot_scale[n] = self.rot_weight_scale[n] * q_qual

        ground = -self._scale_info["ground_shift_m"] if self.scaling == "root_relative" else 0.0
        self.core.set_targets(data, rot_scale, ground_offset=ground)
        for entries in self.core.active:
            for e in entries:
                if e.body in is_2v and is_2v[e.body]:
                    e.task.set_position_cost(e.pos_w * 0.4)

        q_prev = self.core.configuration.q.copy()
        if self.v_max is not None and self._t_solve is not None:
            self.box.set_box(q_prev, self.v_max * dt_step)
            extra.append(self.box)
        if self.wrist_hold is not None:
            extra.append(self.wrist_hold)
        try:
            res = self.core.solve(extra_limits=extra)
        except mink.NoSolutionFound:
            self.core.configuration.update(q_prev)
            return self._hold(skeleton, diag, t0, "ik_infeasible")

        q = self.core.configuration.q.copy()
        q[7:] = np.clip(q[7:], self.lo, self.hi)
        q[3:7] /= np.linalg.norm(q[3:7])

        # 5. Per-leg 3x3 Anisotropic MHE with bent-triangle knee target & unobserved-yaw foot leveling
        s_leg = float(self._scale_info["s_leg"])
        pel_fwd = matrix_from_quat_wxyz(q[3:7])[:, 0]

        for side in SIDES:
            jidx = self._limb_joint_idx[f"{side}_leg"]
            mhe = self._leg_mhe[side]
            ih, ik, ia = KP[f"{side}_hip"], KP[f"{side}_knee"], KP[f"{side}_ankle"]
            ramp = leg_ramp[side]

            v_th, W_th, Om_th = None, None, None
            y_f, Wf, Omf, R_des, wr = None, None, None, None, 0.0
            foot_ori_held = (f"{side}_foot" in self._foot_orientation_held) or (
                frames.poses[f"{side}_foot"].quat_wxyz is None
            )

            if f"{side}_knee" in data and f"{side}_foot" in data and ramp > 0.0:
                u1 = _unit(p[ik] - p[ih])
                u2 = _unit(p[ia] - p[ik])
                if u1 is not None and u2 is not None:
                    L_th = float(self.geom.lengths[side]["thigh"])
                    L_sh = float(self.geom.lengths[side]["shank"])
                    v_th = exact_gmr_bent_knee_vec(u1, u2, L_th, L_sh, self.leg_reach_scale, pel_fwd)
                    alpha_k = self.cov_alpha_2v if is_2v[f"{side}_knee"] else self.cov_alpha_34v
                    W_th, Om_th = anisotropic_weight_and_prec(
                        None if cov is None else cov[ik],
                        w_base=self.w_thigh_base * ramp,
                        scale_lin=s_leg,
                        cov_alpha=alpha_k,
                        sigma_ref_m=self.sigma_ref_m,
                    )

                f_pos, f_quat = data[f"{side}_foot"]
                if f_quat is not None and rot_scale[f"{side}_foot"] > 0.0:
                    R_des = matrix_from_quat_wxyz(f_quat) @ self._foot_rot_off[side]
                    wr = rot_scale[f"{side}_foot"] * ramp
                    R_off_use = R_des
                else:
                    R_off_use = self.core.configuration.get_transform_frame_to_world(
                        self._foot_link[side], "body"
                    ).rotation().as_matrix()
                y_f = f_pos + R_off_use @ self._foot_pos_off[side] - np.array([0.0, 0.0, ground])
                alpha_f = self.cov_alpha_2v if is_2v[f"{side}_foot"] else self.cov_alpha_34v
                ca = None if cov is None else cov[ia]
                if ca is not None and is_2v[f"{side}_knee"] and cov is not None and np.all(np.isfinite(cov[ik])):
                    ca = ca + cov[ik]
                Wf, Omf = anisotropic_weight_and_prec(
                    ca,
                    w_base=self.w_foot_pos * ramp,
                    scale_lin=s_leg,
                    cov_alpha=alpha_f,
                    sigma_ref_m=self.sigma_ref_m,
                )

            q[7 + jidx] = mhe.push_and_solve(
                q, t_s, v_th, W_th, Om_th, y_f, Wf, Omf, R_des, wr, foot_ori_held,
                None if self.v_max is None else self.v_max[jidx],
                q_prev[7:][jidx], dt_step,
            )

        self.core.configuration.update(q)
        diag.solve_ms = 1e3 * (time.perf_counter() - t1)
        self._t_solve = t_s

        # 6. Startup blend from calibration stance
        a = (t_s - self._t_calib_end) / max(float(self.cfg["shared"]["startup_blend_s"]), 1e-9)
        if a < 1.0:
            st = self._q_stance
            q_out = q.copy()
            q_out[:3] = st[:3] + a * (q[:3] - st[:3])
            q_out[7:] = st[7:] + a * (q[7:] - st[7:])
            r0, r1 = rotation_from_quat_wxyz(st[3:7]), rotation_from_quat_wxyz(q[3:7])
            q_out[3:7] = quat_wxyz_from_rotation(r0 * Rotation.from_rotvec(a * (r0.inv() * r1).as_rotvec()))
            q = q_out
            held.append("blend")

        dq = self._velocity(q, t_s)
        self._q_out = q
        self._ref_for_dq = (t_s, q.copy())
        diag.status = "tracking"
        diag.held_groups = tuple(held)
        diag.iterations, diag.task_error = res["iterations"], res["errors"]
        diag.total_ms = 1e3 * (time.perf_counter() - t0)
        self.last_diagnostics = diag
        return self._reference(skeleton, q, dq, "tracking")
