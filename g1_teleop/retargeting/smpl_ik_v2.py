"""Routes 2 & 3 opt-in retargeter: SMPL-IK v2 (`smpl_ik_v2`) with 3x3 Anisotropic 2-View Leg Fusion,
Cauchy IRLS, Causal SE(3) Pelvis 6D MHE, 5-Frame Leg Recovery Ramp, and 2nd-Order Angular Acceleration Prior.

Powers two validated SONIC Mode 2 ('encoder_mode=smpl') routes with the exact same causal retargeter:
  - Route 2 (low-latency + strong occlusion robustness): `output_shape_mode="neutral_beta"` + `sonic_lowlat` (0.06 s)
  - Route 3 (ultra-smooth / minimal shuffles, steady demo): `output_shape_mode="fitted_beta"` + `sonic` v1.1 (0.18 s)

Module contract:
  Inputs:
    - `Skeleton3D` (world frame W, metres, camera PTP `t_capture_s`, optional `covariance_m2` (27, 3, 3) m^2).
    - Config: `configs/retarget_smpl_ik_v2.json` (extends `configs/retarget_smpl_ik.json`).
  Outputs:
    - `SmplReference` (`source="smpl_ik_v2"`, canonical SMPL-24 root-local joints in m, world root quat [w,x,y,z],
      zero lookahead delay).
  Key invariants:
    - Operator calibration, SMPL beta fit, trunk, arms, foot toe direction, and head remain strictly >=3 views.
    - Pure NumPy + SciPy (zero MuJoCo/Mink/DAQP dependency; Python 3.10+ robot-runtime safe).
  Failure behavior:
    - Non-monotonic or non-finite `t_capture_s` raises `ValueError`.
    - Missing `covariance_m2` degrades gracefully to conservative isotropic uncertainty (`sigma = 0.04 m`).
    - Uncalibrated, `LOST`, or trunk-unobserved frames emit `calibrating` or `no_valid_reference` holds.
  Verification:
    - Unit tests: `g1_teleop/tests/test_anisotropic_mhe_routes.py`.
    - Closed-loop MuJoCo simulation report: `g1_teleop/reports/2026-11-22-two-view-leg-mhe-routes.md`
      (SIMULATION ONLY; not a real-robot validation).
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ..config import load_config
from ..contracts.conventions import heading_quat_wxyz, quat_canonical_wxyz, quat_wxyz_from_matrix
from ..contracts.keypoints import KP, TRUNK
from ..contracts.messages import Skeleton3D
from ..contracts.smpl import N_SMPL_JOINTS, N_SMPL_WRISTS, SmplReference
from .anisotropic_mhe import Pelvis6dMheSolver, anisotropic_weight_and_prec, gate_two_view_legs
from .body_frames import deep_update
from .smpl_ik import (
    ACTIVE_ROT_JOINTS,
    N_ACTIVE_ROT,
    N_DOFS,
    SmplIkRetargeter,
    SmplStepDiagnostics,
    _LIMB_JOINTS,
    _so3_exp,
    _so3_inv_right_jacobian,
    _so3_log,
    _unit,
    resolve_smpl_ik_config,
)


def resolve_smpl_ik_v2_config(
    cfg: dict | None = None,
    *,
    output_shape_mode: str | None = None,
) -> tuple[dict, dict, dict]:
    """Load `retarget_smpl_ik_v2.json` and return `(base_smpl_cfg, mhe_2v_cfg, pelvis_mhe_cfg)`."""
    raw = copy.deepcopy(load_config("retarget_smpl_ik_v2") if cfg is None else cfg)
    base_name = str(raw.get("base_config", "retarget_smpl_ik"))
    base = resolve_smpl_ik_config(copy.deepcopy(load_config(base_name)))
    reserved = {"schema_version", "source", "notes", "base_config", "profiles", "mhe_2v", "pelvis_mhe"}
    overrides = {k: v for k, v in raw.items() if k not in reserved}
    if overrides:
        base = deep_update(base, overrides)
    if output_shape_mode is not None:
        if output_shape_mode not in ("fitted_beta", "neutral_beta"):
            raise ValueError(f"output_shape_mode must be 'fitted_beta' or 'neutral_beta', got {output_shape_mode!r}")
        base["output_shape_mode"] = str(output_shape_mode)
    mhe_2v_cfg = dict(raw.get("mhe_2v") or {})
    pelvis_cfg = dict(raw.get("pelvis_mhe") or {})
    return base, mhe_2v_cfg, pelvis_cfg


class SmplIkV2Retargeter(SmplIkRetargeter):
    """Causal SMPL-IK retargeter upgraded with anisotropic 2-view legs, Cauchy IRLS, Pelvis 6D MHE,
    leg recovery ramp, and 2nd-order constant-velocity angular acceleration smoothness."""

    name = "smpl_ik_v2"

    def __init__(
        self,
        cfg: dict | None = None,
        *,
        output_shape_mode: str | None = None,
        **kwargs,
    ) -> None:
        base_cfg, m2_cfg, pel_cfg = resolve_smpl_ik_v2_config(cfg, output_shape_mode=output_shape_mode)
        self.mhe_2v_cfg = m2_cfg
        self.sigma_ref_m = float(m2_cfg.get("sigma_ref_m", 0.025))
        self.cov_alpha_34v = float(m2_cfg.get("cov_alpha_34v", 1.0))
        self.cov_alpha_2v = float(m2_cfg.get("cov_alpha_2v", 1.5))
        self.max_2v_reproj_px = float(m2_cfg.get("max_2v_reproj_px", 10.0))
        self.bone_tol_ratio = float(m2_cfg.get("bone_tol_ratio", 0.18))
        self.max_min_eig_std_m = float(m2_cfg.get("max_min_eig_std_m", 0.08))
        self.cauchy_c2 = float(m2_cfg.get("cauchy_c", 4.0)) ** 2
        self.recovery_ramp_frames = int(m2_cfg.get("recovery_ramp_frames", 5))
        self.vel_pred_gamma = float(m2_cfg.get("vel_pred_gamma", 0.65))
        self.leg_acc_boost = float(m2_cfg.get("leg_acc_boost", 2.0))
        self.pelvis_heading_prior_mult = float(m2_cfg.get("pelvis_heading_prior_mult", 1.8))
        self.omega_ema_tau_s = float(m2_cfg.get("omega_ema_tau_s", 0.04))
        self._pelvis_mhe = Pelvis6dMheSolver(
            horizon=int(pel_cfg.get("horizon", 8)),
            w_pos=float(pel_cfg.get("w_pos", 4000.0)),
            w_rot=float(pel_cfg.get("w_rot", 1200.0)),
            w_pos_acc=float(pel_cfg.get("w_pos_acc", 2.0e-3)),
            w_rot_acc=float(pel_cfg.get("w_rot_acc", 1.5e-3)),
            w_pos_vel=float(pel_cfg.get("w_pos_vel", 5.0e-2)),
            w_rot_vel=float(pel_cfg.get("w_rot_vel", 2.5e-2)),
            w_arr_pos=float(pel_cfg.get("w_arr_pos", 200.0)),
            w_arr_rot=float(pel_cfg.get("w_arr_rot", 100.0)),
            cauchy_pos_m=float(pel_cfg.get("cauchy_pos_m", 0.035)),
            cauchy_rot_deg=float(pel_cfg.get("cauchy_rot_deg", 8.0)),
            iters=int(pel_cfg.get("iters", 2)),
            reset_gap_s=float(pel_cfg.get("reset_gap_s", 0.25)),
        )
        self._cov_override: np.ndarray | None = None
        super().__init__(base_cfg, **kwargs)

    def _reset_v2_state(self) -> None:
        if hasattr(self, "_pelvis_mhe"):
            self._pelvis_mhe.reset()
        self._omega_prev = np.zeros((N_SMPL_JOINTS, 3), dtype=np.float64)
        self._t_solve_prev: float | None = None
        self._leg_was_missing = {"left": False, "right": False}
        self._leg_recover_cnt = {"left": self.recovery_ramp_frames, "right": self.recovery_ramp_frames}
        self.last_2v_used: tuple[str, ...] = ()

    def reset(self) -> None:
        super().reset()
        self._reset_v2_state()

    def _solve_ik_v2(
        self,
        pts: np.ndarray,
        obs_3v: np.ndarray,
        is_2v: np.ndarray,
        cov_m2: np.ndarray | None,
        mid_hip_sm: np.ndarray,
        R_pelvis_sm: np.ndarray,
        held_limbs: set[str],
        leg_ramp: dict[str, float],
        dt_step: float,
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Anisotropic 3x3 + Cauchy IRLS + 2nd-order velocity-predicted SO(3) Gauss-Newton IK over 60 DOFs."""
        ik_cfg = self.cfg["ik"]
        w_cfg = ik_cfg["weights"]
        p_cfg = ik_cfg["pose_prior"]
        v_cfg = ik_cfg["velocity_reg"]
        segs = self._fit_segs
        offsets = self._fit_offsets

        tasks: list[tuple[str, tuple[int, ...], np.ndarray, np.ndarray, np.ndarray | None]] = []
        I3 = np.eye(3, dtype=np.float64)

        lh, rh = pts[KP["left_hip"]], pts[KP["right_hip"]]
        ls, rs = pts[KP["left_shoulder"]], pts[KP["right_shoulder"]]
        mid_hip_raw = 0.5 * (lh + rh)
        mid_sh = 0.5 * (ls + rs)

        tasks.append(("mid_hip", (1, 2), mid_hip_sm, float(w_cfg["mid_hip_pos"]) * I3, None))
        tasks.append(("vec", (1, 2), segs["hip_width"] * R_pelvis_sm[:, 1], float(w_cfg["hip_line_dir"]) * I3, None))
        u_trunk = _unit(mid_sh - mid_hip_raw)
        if u_trunk is not None:
            tasks.append(("trunk", (16, 17, 1, 2), segs["trunk"] * u_trunk, float(w_cfg["trunk_vec"]) * I3, None))
        u_sh = _unit(ls - rs)
        if u_sh is not None:
            tasks.append(("vec", (16, 17), segs["shoulder_width"] * u_sh, float(w_cfg["shoulder_line_dir"]) * I3, None))

        # Legs: 3x3 anisotropic weights + Cauchy IRLS + recovery ramp
        ankle_foot_obs = {"left": False, "right": False}
        for side, h_s, k_s, a_s, f_s in (("left", 1, 4, 7, 10), ("right", 2, 5, 8, 11)):
            if f"{side}_leg" in held_limbs:
                continue
            ramp = leg_ramp[side]
            if ramp <= 0.0:
                continue
            kh, kk, ka = KP[f"{side}_hip"], KP[f"{side}_knee"], KP[f"{side}_ankle"]
            u_th = _unit(pts[kk] - pts[kh])
            u_shk = _unit(pts[ka] - pts[kk])
            ck = None if cov_m2 is None else cov_m2[kk]
            ca = None if cov_m2 is None else cov_m2[ka]
            ak = self.cov_alpha_2v if is_2v[kk] else self.cov_alpha_34v
            aa = self.cov_alpha_2v if is_2v[ka] else self.cov_alpha_34v

            if u_th is not None:
                W_th, Om_th = anisotropic_weight_and_prec(
                    ck, w_base=float(w_cfg["thigh"]) * ramp, scale_lin=1.0, cov_alpha=ak, sigma_ref_m=self.sigma_ref_m,
                )
                tasks.append(("vec", (k_s, h_s), segs["thigh"] * u_th, W_th, Om_th))
            if u_shk is not None:
                c_seg = (ca + ck) if (ca is not None and ck is not None and is_2v[kk]) else ca
                W_sh, Om_sh = anisotropic_weight_and_prec(
                    c_seg, w_base=float(w_cfg["shank"]) * ramp, scale_lin=1.0, cov_alpha=aa, sigma_ref_m=self.sigma_ref_m,
                )
                tasks.append(("vec", (a_s, k_s), segs["shank"] * u_shk, W_sh, Om_sh))
            if u_th is not None and u_shk is not None:
                v_reach = segs["thigh"] * u_th + segs["shank"] * u_shk
                W_rc, Om_rc = anisotropic_weight_and_prec(
                    ca, w_base=float(w_cfg["leg_reach"]) * ramp, scale_lin=1.0, cov_alpha=aa, sigma_ref_m=self.sigma_ref_m,
                )
                tasks.append(("vec", (a_s, h_s), v_reach, W_rc, Om_rc))

            # Foot direction STRICTLY >=3 views (never fabricated from 2-view toes)
            bt, st = KP[f"{side}_big_toe"], KP[f"{side}_small_toe"]
            toes = [pts[i] for i in (bt, st) if obs_3v[i]]
            if toes and obs_3v[ka]:
                u_ft = _unit(np.mean(toes, axis=0) - pts[ka])
                if u_ft is not None:
                    tasks.append(("vec", (f_s, a_s), segs["foot"] * u_ft, (float(w_cfg["foot"]) * ramp) * I3, None))
                    ankle_foot_obs[side] = True

        # Arms (strictly >=3v contract)
        wrist_hand_obs = {"left": False, "right": False}
        for side, s_s, e_s, w_s, h_s in (("left", 16, 18, 20, 22), ("right", 17, 19, 21, 23)):
            if f"{side}_arm" in held_limbs:
                continue
            ks, ke, kw = KP[f"{side}_shoulder"], KP[f"{side}_elbow"], KP[f"{side}_wrist"]
            u_ua = _unit(pts[ke] - pts[ks])
            u_fa = _unit(pts[kw] - pts[ke])
            if u_ua is not None:
                tasks.append(("vec", (e_s, s_s), segs["upper_arm"] * u_ua, float(w_cfg["upper_arm"]) * I3, None))
            if u_fa is not None:
                tasks.append(("vec", (w_s, e_s), segs["forearm"] * u_fa, float(w_cfg["forearm"]) * I3, None))
            if u_ua is not None and u_fa is not None:
                tasks.append((
                    "vec", (w_s, s_s),
                    segs["upper_arm"] * u_ua + segs["forearm"] * u_fa,
                    float(w_cfg["arm_reach"]) * I3, None,
                ))
            if self.use_hand_targets:
                im, pm = KP[f"{side}_index_mcp"], KP[f"{side}_pinky_mcp"]
                mcps = [pts[i] for i in (im, pm) if obs_3v[i]]
                if mcps:
                    u_hd = _unit(np.mean(mcps, axis=0) - pts[kw])
                    if u_hd is not None:
                        tasks.append(("vec", (h_s, w_s), segs["hand"] * u_hd, float(w_cfg["hand"]) * I3, None))
                        wrist_hand_obs[side] = True

        # Head (strictly >=3v)
        le, re = KP["left_ear"], KP["right_ear"]
        head_pt = (
            0.5 * (pts[le] + pts[re]) if (obs_3v[le] and obs_3v[re])
            else (pts[KP["nose"]] if obs_3v[KP["nose"]] else None)
        )
        if head_pt is not None:
            u_hd = _unit(head_pt - mid_sh)
            if u_hd is not None:
                tasks.append(("head", (15, 16, 17), segs["head"] * u_hd, float(w_cfg["head"]) * I3, None))

        prior_w = np.zeros((N_ACTIVE_ROT, 3), dtype=np.float64)
        vel_w = np.zeros(N_ACTIVE_ROT, dtype=np.float64)
        held_joint_set: set[int] = set()
        for limb in held_limbs:
            held_joint_set.update(_LIMB_JOINTS[limb])

        for slot, j in enumerate(ACTIVE_ROT_JOINTS):
            if j == 0:
                vel_w[slot] = float(v_cfg["root_rot"]) * 1.5
            elif j in (3, 6, 9):
                prior_w[slot] = float(p_cfg["spine"])
                vel_w[slot] = float(v_cfg["spine"])
            elif j in (13, 14):
                prior_w[slot] = float(p_cfg["collar"])
                vel_w[slot] = float(v_cfg["collar"])
            elif j == 12:
                prior_w[slot] = float(p_cfg["neck"])
                vel_w[slot] = float(v_cfg["neck"])
            elif j in (1, 2):
                prior_w[slot] = [float(p_cfg["hip_flex_abd"]), float(p_cfg["hip_flex_abd"]), float(p_cfg["hip_twist"])]
                vel_w[slot] = float(v_cfg["hip"]) * self.leg_acc_boost
            elif j in (4, 5):
                prior_w[slot] = [float(p_cfg["knee_nonhinge"]), float(p_cfg["knee_flex"]), float(p_cfg["knee_nonhinge"])]
                vel_w[slot] = float(v_cfg["knee"]) * self.leg_acc_boost
            elif j in (7, 8):
                side = "left" if j == 7 else "right"
                prior_w[slot] = float(p_cfg["ankle_observed"] if ankle_foot_obs[side] else p_cfg["ankle_unobserved"])
                vel_w[slot] = float(v_cfg["ankle"]) * self.leg_acc_boost
            elif j in (16, 17):
                prior_w[slot] = [float(p_cfg["shoulder_swing"]), float(p_cfg["shoulder_twist"]), float(p_cfg["shoulder_swing"])]
                vel_w[slot] = float(v_cfg["shoulder"])
            elif j in (18, 19):
                prior_w[slot] = [float(p_cfg["elbow_nonhinge"]), float(p_cfg["elbow_nonhinge"]), float(p_cfg["elbow_flex"])]
                vel_w[slot] = float(v_cfg["elbow"])
            elif j in (20, 21):
                side = "left" if j == 20 else "right"
                prior_w[slot] = float(p_cfg["wrist_observed"] if wrist_hand_obs[side] else p_cfg["wrist_unobserved"])
                vel_w[slot] = float(v_cfg["wrist"])

        R_prev = self._R_state.copy()
        R_pred = R_prev.copy()
        if self._warm_initialized and 0.0 < dt_step <= 0.15:
            for j in ACTIVE_ROT_JOINTS:
                if j not in held_joint_set:
                    step_w = np.clip(self.vel_pred_gamma * self._omega_prev[j] * dt_step, -0.25, 0.25)
                    R_pred[j] = R_prev[j] @ _so3_exp(step_w)
            self._clamp_local_rotations(R_pred)

        if not self._warm_initialized:
            R_cur = self._neutral_stand_R.copy()
            R_cur[0] = R_pelvis_sm.copy()
            transl_cur = mid_hip_sm - R_cur[0] @ (0.5 * (offsets[1] + offsets[2]))
            vel_scale = 0.0
        else:
            R_cur = R_pred.copy()
            transl_cur = self._transl_state.copy()
            vel_scale = 1.0

        R_prior_target = np.broadcast_to(I3, (N_SMPL_JOINTS, 3, 3)).copy()
        R_prior_target[16] = self._neutral_stand_R[16]
        R_prior_target[17] = self._neutral_stand_R[17]

        w_pelvis_ori = float(w_cfg.get("pelvis_heading_prior", 3.5)) * self.pelvis_heading_prior_mult
        max_iter = int(ik_cfg.get("max_iter", 10))
        tol_step = float(ik_cfg.get("tol_step", 1e-4))
        lm_damp = float(ik_cfg.get("lm_damping", 1e-2))

        n_tasks = len(tasks)
        S_mat = np.zeros((n_tasks, N_SMPL_JOINTS), dtype=np.float64)
        targets_mat = np.zeros((n_tasks, 3), dtype=np.float64)
        W_arr = np.zeros((n_tasks, 3, 3), dtype=np.float64)
        Om_arr = np.zeros((n_tasks, 3, 3), dtype=np.float64)
        has_cauchy = np.zeros(n_tasks, dtype=bool)
        for t_idx, (kind, idx_t, target, W3, Om3) in enumerate(tasks):
            targets_mat[t_idx] = target
            W_arr[t_idx] = W3
            if Om3 is not None:
                Om_arr[t_idx] = Om3
                has_cauchy[t_idx] = True
            if kind == "mid_hip":
                S_mat[t_idx, idx_t[0]] = 0.5
                S_mat[t_idx, idx_t[1]] = 0.5
            elif kind == "vec":
                S_mat[t_idx, idx_t[0]] = 1.0
                S_mat[t_idx, idx_t[1]] = -1.0
            elif kind == "trunk":
                S_mat[t_idx, idx_t[0]] = 0.5
                S_mat[t_idx, idx_t[1]] = 0.5
                S_mat[t_idx, idx_t[2]] = -0.5
                S_mat[t_idx, idx_t[3]] = -0.5
            else:
                S_mat[t_idx, idx_t[0]] = 1.0
                S_mat[t_idx, idx_t[1]] = -0.5
                S_mat[t_idx, idx_t[2]] = -0.5

        final_cost = 0.0
        n_iters = 0
        for it in range(max_iter):
            n_iters = it + 1
            pos, R_g = self.body_model.fk_world(transl_cur, R_cur, offsets)
            J_pos = self.body_model.position_jacobians(pos, R_g)

            r_mat = (S_mat @ pos) - targets_mat
            J_t = np.tensordot(S_mat, J_pos, axes=([1], [0]))

            rw = np.ones(n_tasks, dtype=np.float64)
            if np.any(has_cauchy):
                d2 = np.einsum("ti,tij,tj->t", r_mat[has_cauchy], Om_arr[has_cauchy], r_mat[has_cauchy])
                rw[has_cauchy] = 1.0 / (1.0 + d2 / self.cauchy_c2)
            W_eff = rw[:, None, None] * W_arr

            WJ = np.einsum("tab,tbd->tad", W_eff, J_t)
            Wr = np.einsum("tab,tb->ta", W_eff, r_mat)
            H = np.einsum("tai,taj->ij", J_t, WJ)
            g = np.einsum("tai,ta->i", J_t, Wr)
            cost = 0.5 * float(np.sum(r_mat * Wr))

            if w_pelvis_ori > 0.0:
                r_ori = _so3_log(R_pelvis_sm.T @ R_cur[0])
                Jr = _so3_inv_right_jacobian(r_ori)
                cost += 0.5 * w_pelvis_ori * float(r_ori @ r_ori)
                H[3:6, 3:6] += w_pelvis_ori * (Jr.T @ Jr)
                g[3:6] += w_pelvis_ori * (Jr.T @ r_ori)

            for slot, j in enumerate(ACTIVE_ROT_JOINTS):
                col = 3 + 3 * slot
                if j in held_joint_set:
                    r_lock = _so3_log(R_prev[j].T @ R_cur[j])
                    H[col:col + 3, col:col + 3] += 1e4 * I3
                    g[col:col + 3] += 1e4 * r_lock
                    continue
                if j >= 1 and np.any(prior_w[slot] > 0.0):
                    r_p = _so3_log(R_prior_target[j].T @ R_cur[j])
                    Jr = _so3_inv_right_jacobian(r_p)
                    W = np.diag(prior_w[slot])
                    cost += 0.5 * float(r_p @ (W @ r_p))
                    H[col:col + 3, col:col + 3] += Jr.T @ W @ Jr
                    g[col:col + 3] += Jr.T @ (W @ r_p)
                if vel_scale > 0.0 and vel_w[slot] > 0.0:
                    wv = vel_scale * vel_w[slot]
                    r_a = _so3_log(R_pred[j].T @ R_cur[j])
                    Jr = _so3_inv_right_jacobian(r_a)
                    cost += 0.5 * wv * float(r_a @ r_a)
                    H[col:col + 3, col:col + 3] += wv * (Jr.T @ Jr)
                    g[col:col + 3] += wv * (Jr.T @ r_a)

            H[np.diag_indices(N_DOFS)] += lm_damp
            try:
                dx = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dx = -np.linalg.lstsq(H, g, rcond=None)[0]

            max_rot = float(np.max(np.abs(dx[3:])))
            if max_rot > 0.5:
                dx *= 0.5 / max_rot

            transl_cur = transl_cur + dx[0:3]
            for slot, j in enumerate(ACTIVE_ROT_JOINTS):
                if j in held_joint_set:
                    R_cur[j] = R_prev[j]
                    continue
                col = 3 + 3 * slot
                R_cur[j] = R_cur[j] @ _so3_exp(dx[col:col + 3])
            self._clamp_local_rotations(R_cur)
            final_cost = cost
            if float(np.linalg.norm(dx)) < tol_step:
                break

        return transl_cur, R_cur, final_cost, n_iters

    def step_with_cov(self, skeleton: Skeleton3D, cov_m2: np.ndarray | None = None) -> SmplReference:
        """Step with an explicit external `(27, 3, 3)` covariance array (for logs without `skeleton.covariance_m2`)."""
        self._cov_override = cov_m2
        try:
            return self.step(skeleton)
        finally:
            self._cov_override = None

    def step(self, skeleton: Skeleton3D) -> SmplReference:
        t_wall0 = time.perf_counter()
        t_cap = float(skeleton.t_capture_s)
        if not math.isfinite(t_cap):
            raise ValueError("skeleton.t_capture_s must be finite")
        if self._last_t is not None and t_cap <= self._last_t:
            raise ValueError(f"skeleton.t_capture_s must be strictly increasing ({t_cap} <= {self._last_t})")
        dt_step = 0.02 if self._t_solve_prev is None else max(1e-3, min(t_cap - self._t_solve_prev, 0.2))
        self._last_t = t_cap

        cov = skeleton.covariance_m2 if self._cov_override is None else self._cov_override

        cal_obs = self.calibration.observe(skeleton)
        if cal_obs.recalibrated is not None:
            self._warm_initialized = False
            self._track_start_t = None
            self._prev_held.clear()
            self._blend_start.clear()
            self._reset_v2_state()
        if cal_obs.just_calibrated and self.calibration.result is not None:
            self._on_calibrated(self.calibration.result)

        pts = np.asarray(skeleton.points_m, dtype=np.float64)
        obs_3v = self._observed_mask(skeleton)

        if not cal_obs.calibrated or self.calibration.result is None:
            yaw, xy = 0.0, (0.0, 0.0)
            if all(obs_3v[KP[n]] for n in TRUNK):
                lh, rh = pts[KP["left_hip"]], pts[KP["right_hip"]]
                ls, rs = pts[KP["left_shoulder"]], pts[KP["right_shoulder"]]
                y_p, z_t = _unit(lh - rh), _unit(0.5 * (ls + rs) - 0.5 * (lh + rh))
                if y_p is not None and z_t is not None:
                    x_p = _unit(np.cross(y_p, z_t))
                    if x_p is not None:
                        yaw = math.atan2(float(x_p[1]), float(x_p[0]))
                mh = 0.5 * (lh + rh)
                xy = (float(mh[0]), float(mh[1]))
            ref = self.neutral_standing_reference(
                root_xy=xy, yaw_rad=yaw, seq=skeleton.seq, t_capture_s=t_cap,
                status="calibrating", source=self.name,
            )
            self._last_ref = ref
            self.last_2v_used = ()
            self.last_diagnostics = SmplStepDiagnostics(
                status="calibrating", calibration_state=cal_obs.state, calibration=cal_obs,
                betas=self.betas.copy(), reasons=cal_obs.reasons,
                total_ms=1e3 * (time.perf_counter() - t_wall0),
            )
            return ref

        trunk_ok = all(obs_3v[KP[n]] for n in TRUNK)
        accepted = (cal_obs.frame_accepted or cal_obs.just_calibrated) and trunk_ok and (skeleton.tracking_state != "LOST")
        if not accepted:
            if self._last_ref is not None:
                ref = SmplReference(
                    seq=int(skeleton.seq), t_capture_s=t_cap, t_host_publish_s=math.nan,
                    root_pos_m=self._last_ref.root_pos_m.copy(),
                    root_quat_wxyz=self._last_ref.root_quat_wxyz.copy(),
                    joints_local_m=self._last_ref.joints_local_m.copy(),
                    wrist_q6_rad=self._last_ref.wrist_q6_rad.copy(),
                    status="no_valid_reference", source=self.name,
                )
            else:
                ref = self.neutral_standing_reference(
                    seq=skeleton.seq, t_capture_s=t_cap, status="no_valid_reference", source=self.name,
                )
            self._last_ref = ref
            self.last_2v_used = ()
            reasons = ("skeleton_lost",) if skeleton.tracking_state == "LOST" else (
                cal_obs.reasons if cal_obs.reasons else ("trunk_unobserved",)
            )
            self.last_diagnostics = SmplStepDiagnostics(
                status="no_valid_reference", calibration_state=cal_obs.state, calibration=cal_obs,
                betas=self.betas.copy(), reasons=reasons,
                total_ms=1e3 * (time.perf_counter() - t_wall0),
            )
            return ref

        lh, rh = pts[KP["left_hip"]], pts[KP["right_hip"]]
        ls, rs = pts[KP["left_shoulder"]], pts[KP["right_shoulder"]]
        y_p = _unit(lh - rh)
        z_t = _unit(0.5 * (ls + rs) - 0.5 * (lh + rh))
        if y_p is None or z_t is None:
            ref = self.neutral_standing_reference(
                seq=skeleton.seq, t_capture_s=t_cap, status="no_valid_reference", source=self.name,
            )
            self._last_ref = ref
            self.last_2v_used = ()
            self.last_diagnostics = SmplStepDiagnostics(
                status="no_valid_reference", calibration_state=cal_obs.state, calibration=cal_obs,
                betas=self.betas.copy(), reasons=("degenerate_trunk",),
                total_ms=1e3 * (time.perf_counter() - t_wall0),
            )
            return ref

        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_world = _unit(world_up - float(np.dot(world_up, y_p)) * y_p)
        u_trunk = _unit(z_t - float(np.dot(z_t, y_p)) * y_p)
        if u_world is not None and u_trunk is not None:
            x_world = np.cross(y_p, u_world)
            trunk_pitch = math.atan2(float(np.dot(u_trunk, x_world)), float(np.dot(u_trunk, u_world)))
            pelvis_pitch = self.pelvis_trunk_share * trunk_pitch
            z_p = math.cos(pelvis_pitch) * u_world + math.sin(pelvis_pitch) * x_world
            x_p = np.cross(y_p, z_p)
        else:
            x_p = _unit(np.cross(y_p, z_t))
            if x_p is None:
                x_p = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            z_p = np.cross(x_p, y_p)
        R_pelvis_raw = np.column_stack([x_p, y_p, z_p])
        mid_hip_raw = 0.5 * (lh + rh)

        mid_hip_sm, R_pelvis_sm = self._pelvis_mhe.push_and_solve(mid_hip_raw, R_pelvis_raw, t_cap)

        is_2v, used_2v = gate_two_view_legs(
            skeleton,
            self.calibration.result,
            calibrated=(self.calibration.state == "calibrated"),
            min_views=self.min_views,
            max_reproj_px=self.max_2v_reproj_px,
            bone_tol_ratio=self.bone_tol_ratio,
            max_min_eig_std_m=self.max_min_eig_std_m,
            cov_m2=cov,
        )
        obs_eff = obs_3v | is_2v
        self.last_2v_used = used_2v

        held_limbs: set[str] = set()
        leg_ramp: dict[str, float] = {}
        for side in ("left", "right"):
            if not (obs_eff[KP[f"{side}_knee"]] and obs_eff[KP[f"{side}_ankle"]]):
                held_limbs.add(f"{side}_leg")
                self._leg_was_missing[side] = True
                self._leg_recover_cnt[side] = 0
                leg_ramp[side] = 0.0
            else:
                if self._leg_was_missing[side]:
                    self._leg_recover_cnt[side] += 1
                    f = min(1.0, self._leg_recover_cnt[side] / max(self.recovery_ramp_frames, 1))
                    leg_ramp[side] = f * f
                    if self._leg_recover_cnt[side] >= self.recovery_ramp_frames:
                        self._leg_was_missing[side] = False
                else:
                    leg_ramp[side] = 1.0
            if not self._arm_ok(side, pts, obs_3v, self.calibration.result):
                held_limbs.add(f"{side}_arm")

        t_solve0 = time.perf_counter()
        transl, R_sol, ik_cost, n_iters = self._solve_ik_v2(
            pts, obs_3v, is_2v, cov, mid_hip_sm, R_pelvis_sm, held_limbs, leg_ramp, dt_step
        )
        solve_ms = 1e3 * (time.perf_counter() - t_solve0)

        if self._warm_initialized and 0.0 < dt_step <= 0.15:
            a_w = dt_step / (self.omega_ema_tau_s + dt_step)
            for j in ACTIVE_ROT_JOINTS:
                w_raw = _so3_log(self._R_state[j].T @ R_sol[j]) / dt_step
                self._omega_prev[j] = (1.0 - a_w) * self._omega_prev[j] + a_w * np.clip(w_raw, -12.0, 12.0)
        else:
            self._omega_prev[:] = 0.0
        self._t_solve_prev = t_cap
        self._transl_state = transl.copy()
        self._R_state = R_sol.copy()
        self._warm_initialized = True

        R_pub = R_sol.copy()
        if self.release_blend_s > 0.0:
            for limb in ("left_leg", "right_leg", "left_arm", "right_arm"):
                if limb in self._prev_held and limb not in held_limbs:
                    snap = {j: self._R_published[j].copy() for j in _LIMB_JOINTS[limb]}
                    self._blend_start[limb] = (t_cap, snap)
                if limb in self._blend_start:
                    t0_b, snap = self._blend_start[limb]
                    alpha = (t_cap - t0_b) / self.release_blend_s
                    if alpha >= 1.0:
                        del self._blend_start[limb]
                    else:
                        a = max(0.0, alpha)
                        for j, R_from in snap.items():
                            R_pub[j] = R_from @ _so3_exp(a * _so3_log(R_from.T @ R_sol[j]))
        self._prev_held = set(held_limbs)

        if self._track_start_t is None:
            self._track_start_t = t_cap
            self._startup_R0 = self._neutral_stand_R.copy()
            q_h = heading_quat_wxyz(quat_wxyz_from_matrix(R_pub[0]))
            self._startup_R0[0] = Rotation.from_quat(q_h[[1, 2, 3, 0]]).as_matrix()
            self._startup_transl0 = np.array([transl[0], transl[1], self._neutral_hip_z], dtype=np.float64)

        transl_pub = transl.copy()
        if self.startup_blend_s > 0.0 and self._startup_R0 is not None and self._startup_transl0 is not None:
            a_st = (t_cap - self._track_start_t) / self.startup_blend_s
            if a_st < 1.0:
                a = max(0.0, a_st)
                transl_pub = (1.0 - a) * self._startup_transl0 + a * transl
                for j in ACTIVE_ROT_JOINTS:
                    R_pub[j] = self._startup_R0[j] @ _so3_exp(a * _so3_log(self._startup_R0[j].T @ R_pub[j]))

        self._R_published = R_pub.copy()
        joints_local = self.body_model.fk_local(R_pub, self._out_offsets)
        q_root = quat_canonical_wxyz(quat_wxyz_from_matrix(R_pub[0]))

        ref = SmplReference(
            seq=int(skeleton.seq),
            t_capture_s=t_cap,
            t_host_publish_s=math.nan,
            root_pos_m=transl_pub,
            root_quat_wxyz=q_root,
            joints_local_m=joints_local,
            wrist_q6_rad=np.zeros(N_SMPL_WRISTS, dtype=np.float64),
            status="tracking",
            source=self.name,
        )
        self._last_ref = ref
        self.last_diagnostics = SmplStepDiagnostics(
            status="tracking",
            held_groups=tuple(sorted(held_limbs)),
            solve_ms=solve_ms,
            total_ms=1e3 * (time.perf_counter() - t_wall0),
            ik_cost=ik_cost,
            iterations=n_iters,
            calibration_state=cal_obs.state,
            calibration=cal_obs,
            betas=self.betas.copy(),
            reasons=(),
        )
        return ref
