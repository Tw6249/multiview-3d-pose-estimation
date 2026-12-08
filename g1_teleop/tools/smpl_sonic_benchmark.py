"""Closed-loop MuJoCo A/B benchmark: Route 2 (SMPL-IK -> SONIC Mode 2) vs Mainline (GMR -> SONIC Mode 0).

SIMULATION ONLY (MuJoCo TwistPlant, 1 ms PGS, variant='wrist_implicit_damping'). Nothing reported by this tool is a
real-robot or hardware validation.

Inputs:
  Same 10 recorded Skeleton3D episodes as `walking_benchmark.py`:
    walk_w0, walk_w1, walk_w2, walk_w3, walk_w4, walk_edge, walk_cont_140s (live_frames_walk_20261113),
    mamma (mamma_3a_gmr_v8), seq2_up (seq2_upright_v8), seq2_sp (seq2_sports_v8).
  Configs: wbc_sonic.json, wbc_sonic_lowlat.json, wbc_controller.json, retarget_gmr.json, retarget_smpl_ik.json.
Outputs:
  JSON summary (default outputs/g1_teleop/smpl_sonic_benchmark/summary.json) and compact console table comparing
  survival, horizontal path/net tracking, tilt, >5 Hz shake, gait fidelity (liftoffs, short shuffles, extra/missed
  swings), and per-frame retargeting CPU latency.
Fairness / Integrity:
  All variants share the exact same Skeleton3D inputs, MuJoCo physics plant (TwistPlant 1 ms PGS
  wrist_implicit_damping), PD gains, TargetSlewLimiter, and startup hold/blend schedule. No physics parameter or
  error metric is altered or clamped between branches.

Usage:
  OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.smpl_sonic_benchmark \
      [--variants gmr_sonic_v11 gmr_sonic_lowlat smpl_sonic_v11 smpl_sonic_lowlat] \
      [--episodes walk_w0 walk_w2 ...] [--out PATH]
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np                                                                       # noqa: E402
from scipy.spatial.transform import Rotation, Slerp                                      # noqa: E402

from ..assets import output_dir                                                          # noqa: E402
from ..config import load_config                                                         # noqa: E402
from ..contracts.conventions import (                                                    # noqa: E402
    heading_quat_wxyz, quat_canonical_wxyz, tilt_rad_from_quat_wxyz, yaw_from_quat_wxyz,
)
from ..contracts.messages import N_JOINTS, VALID_TRACKING_STATUS, Skeleton3D             # noqa: E402
from ..contracts.robot_spec import RobotSpec, load_robot_spec                            # noqa: E402
from ..contracts.smpl import N_SMPL_JOINTS, N_SMPL_WRISTS, SmplReference                 # noqa: E402
from ..eval.gait import air_from_height, gait_fidelity                                   # noqa: E402
from ..eval.metrics import best_lag, windowed_hf_rms                                     # noqa: E402
from ..retargeting.smpl_ik import SmplIkRetargeter, blend_smpl_reference, resolve_smpl_ik_config  # noqa: E402
from ..retargeting.smpl_ik_v2 import SmplIkV2Retargeter                                      # noqa: E402
from ..wbc_deploy.policy_binding import bind_policy_controller_config                     # noqa: E402
from ..wbc_deploy.policies.sonic import SonicPolicy, default_reference as sonic_default_ref  # noqa: E402
from .twist_sim_check import (                                                           # noqa: E402
    TILT_LIMIT_DEG, TwistPlant, initial_joints, prepare_sim_assets,
)
from .vision_to_physics import slew_filter                                               # noqa: E402
from .walking_benchmark import (                                                         # noqa: E402
    DEFAULT_PATH_EPISODES,
    evaluate_path_episode,
    load_episode_skeletons,
    operator_xy_summary,
    retarget_episode,
)


def _min_jerk(s: float) -> float:
    u = min(max(float(s), 0.0), 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


class SmplPathSchedule:
    """Causal 50 Hz SMPL reference conditioner + minimum-jerk loss fallback mirroring ControllerPathSchedule.

    Applies:
      - 1.0 s neutral stance hold + 1.0 s blend into frame 0 (matching ControllerPathSchedule);
      - Causal `rate_match` interpolation (`delay_s = 0.04 s`) between arrived camera keyframes + exponential EMA
        (`q_ema_tau_s = 0.045 s`) on root_pos / joints_local / SLERP(root_quat), matching `wbc_controller.json`
        `reference_conditioning.per_control.policy`;
      - Minimum-jerk S-curve loss fallback to neutral stance over `return_s = 2.0 s` and `recover_blend_s = 0.5 s`
        on invalid frames (matching `wbc_controller.json` `loss_fallback.natural`).
    """

    def __init__(
        self,
        stream: dict,
        stance_ref: SmplReference,
        ctrl_cfg: dict,
        *,
        hold_s: float = 1.0,
        blend_s: float = 1.0,
    ) -> None:
        self.t: np.ndarray = stream["t"]
        self.refs: list[SmplReference] = stream["references"]
        self.valid: np.ndarray = stream["valid"]
        self.stance_ref = stance_ref
        self.hold_s = float(hold_s)
        self.blend_s = float(blend_s)

        rc = ctrl_cfg.get("reference_conditioning", {})
        pc = rc.get("per_control", {}).get("policy", rc)
        self.cond_mode = str(pc.get("mode", "rate_match"))
        self.delay_s = float(pc.get("delay_s", 0.04)) if self.cond_mode == "rate_match" else 0.0
        self.ema_tau_s = float(pc.get("q_ema_tau_s", 0.045)) if self.cond_mode != "off" else 0.0

        lf = ctrl_cfg.get("loss_fallback", {})
        nat = lf.get("natural", {})
        self.return_s = float(nat.get("return_s", 2.0))
        self.recover_blend_s = float(nat.get("recover_blend_s", 0.5))

        self._ema_pos: np.ndarray | None = None
        self._ema_quat: np.ndarray | None = None
        self._ema_jl: np.ndarray | None = None
        self._ema_wr: np.ndarray | None = None
        self._last_tau: float | None = None

        self._fb_state = "tracking"
        self._fb_t0 = 0.0
        self._fb_snap: SmplReference | None = None
        self._last_out: SmplReference = stance_ref
        self.fallback_status: list[str] = []

    @property
    def start_s(self) -> float:
        return self.hold_s + self.blend_s

    @property
    def duration_s(self) -> float:
        return self.start_s + float(self.t[-1] - self.t[0])

    def _sample_raw_causal(self, stream_t: float) -> tuple[SmplReference, bool, int]:
        """Strictly causal keyframe lookup / rate_match interpolation at elapsed stream time `stream_t` (>= 0)."""
        t0 = float(self.t[0])
        t_arrived = t0 + stream_t
        k_latest = int(np.searchsorted(self.t, t_arrived + 1e-9, side="right") - 1)
        k_latest = min(max(k_latest, 0), len(self.refs) - 1)
        if not bool(self.valid[k_latest]):
            return self.refs[k_latest], False, k_latest

        if self.delay_s > 0.0 and k_latest > 0:
            t_query = max(t0, t_arrived - self.delay_s)
            k_hi = int(np.searchsorted(self.t, t_query, side="right"))
            k_hi = min(k_hi, k_latest)
            k_lo = max(0, k_hi - 1)
            if k_hi > k_lo and bool(self.valid[k_lo]) and bool(self.valid[k_hi]):
                dt_seg = float(self.t[k_hi] - self.t[k_lo])
                if dt_seg > 1e-6:
                    a = min(max((t_query - float(self.t[k_lo])) / dt_seg, 0.0), 1.0)
                    r = blend_smpl_reference(self.refs[k_lo], self.refs[k_hi], a, seq=self.refs[k_hi].seq)
                    r.status = "tracking"
                    return r, True, k_hi
        return self.refs[k_latest], True, k_latest

    def _apply_ema(self, ref: SmplReference, tau: float) -> SmplReference:
        if self._ema_pos is None or self.ema_tau_s <= 0.0 or self._last_tau is None:
            self._ema_pos = ref.root_pos_m.copy()
            self._ema_quat = ref.root_quat_wxyz.copy()
            self._ema_jl = ref.joints_local_m.copy()
            self._ema_wr = ref.wrist_q6_rad.copy()
            self._last_tau = tau
            return ref
        dt = max(tau - self._last_tau, 1e-4)
        self._last_tau = tau
        alpha = 1.0 - math.exp(-dt / self.ema_tau_s)
        self._ema_pos = (1.0 - alpha) * self._ema_pos + alpha * ref.root_pos_m
        self._ema_jl = (1.0 - alpha) * self._ema_jl + alpha * ref.joints_local_m
        self._ema_wr = (1.0 - alpha) * self._ema_wr + alpha * ref.wrist_q6_rad
        ra = Rotation.from_quat(self._ema_quat[[1, 2, 3, 0]])
        rb = Rotation.from_quat(ref.root_quat_wxyz[[1, 2, 3, 0]])
        q_xyzw = Slerp([0.0, 1.0], Rotation.concatenate([ra, rb]))([alpha])[0].as_quat()
        self._ema_quat = quat_canonical_wxyz(np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))
        return SmplReference(
            seq=ref.seq, t_capture_s=ref.t_capture_s, t_host_publish_s=tau,
            root_pos_m=self._ema_pos.copy(), root_quat_wxyz=self._ema_quat.copy(),
            joints_local_m=self._ema_jl.copy(), wrist_q6_rad=self._ema_wr.copy(),
            status=ref.status, source=ref.source,
        )

    def __call__(self, tau: float, seq: int) -> tuple[SmplReference, int]:
        if tau < self.hold_s:
            out = copy.deepcopy(self.stance_ref)
            out.seq = seq
            out.t_host_publish_s = tau
            self._last_out = out
            self.fallback_status.append("stance")
            return out, -1

        if tau < self.start_s:
            r0 = self.refs[0]
            a = (tau - self.hold_s) / max(self.blend_s, 1e-6)
            out = blend_smpl_reference(self.stance_ref, r0, a, seq=seq)
            out.t_host_publish_s = tau
            self._ema_pos = out.root_pos_m.copy()
            self._ema_quat = out.root_quat_wxyz.copy()
            self._ema_jl = out.joints_local_m.copy()
            self._ema_wr = out.wrist_q6_rad.copy()
            self._last_tau = tau
            self._last_out = out
            self._fb_state = "tracking"
            self.fallback_status.append("recovering")
            return out, -1

        raw_ref, is_valid, k_idx = self._sample_raw_causal(tau - self.start_s)
        if is_valid:
            cond = self._apply_ema(raw_ref, tau)
            if self._fb_state in ("returning", "stance"):
                self._fb_state = "recovering"
                self._fb_t0 = tau
                self._fb_snap = self._last_out
            if self._fb_state == "recovering":
                s = (tau - self._fb_t0) / max(self.recover_blend_s, 1e-6)
                if s >= 1.0 or self._fb_snap is None:
                    self._fb_state = "tracking"
                    out = cond
                else:
                    out = blend_smpl_reference(self._fb_snap, cond, _min_jerk(s), seq=seq)
                    out.status = "recovering"
            else:
                out = cond
        else:
            if self._fb_state not in ("returning", "stance"):
                self._fb_state = "returning"
                self._fb_t0 = tau
                self._fb_snap = self._last_out
            # Anchor stance at current XY + heading so the robot settles in place rather than snapping back to origin
            st_local = SmplReference(
                seq=seq, t_capture_s=raw_ref.t_capture_s, t_host_publish_s=tau,
                root_pos_m=np.array([self._fb_snap.root_pos_m[0], self._fb_snap.root_pos_m[1], self.stance_ref.root_pos_m[2]]),
                root_quat_wxyz=heading_quat_wxyz(self._fb_snap.root_quat_wxyz),
                joints_local_m=self.stance_ref.joints_local_m.copy(),
                wrist_q6_rad=np.zeros(N_SMPL_WRISTS, dtype=np.float64),
                status="stance", source="stance",
            )
            s = (tau - self._fb_t0) / max(self.return_s, 1e-6)
            if s >= 1.0:
                self._fb_state = "stance"
                out = st_local
            else:
                out = blend_smpl_reference(self._fb_snap, st_local, _min_jerk(s), seq=seq)
                out.status = "returning_to_stance"

        self._last_out = out
        self.fallback_status.append(self._fb_state)
        return out, k_idx


_G1_LEG_M: float | None = None


def g1_leg_length_m() -> float:
    """G1 thigh + shank (m) of the retargeting geometry: the numerator of the GMR / keypoint_ik operator scale."""
    global _G1_LEG_M
    if _G1_LEG_M is None:
        from ..retargeting.robot_model import load_kinematic_model, retarget_geometry
        rcfg = load_config("retarget_keypoint_ik")["robot"]
        spec = load_robot_spec(rcfg["spec_config"])
        _G1_LEG_M = float(retarget_geometry(load_kinematic_model(rcfg, spec), rcfg["bodies"]).robot_leg_length_m)
    return _G1_LEG_M


def smpl_knee_angles_rad(joints_local_m: np.ndarray) -> np.ndarray:
    """Compute (2,) [left, right] human knee flexion angle (rad) from SMPL-24 local joint positions."""
    out = np.zeros(2, dtype=np.float64)
    for s, (h, k, a) in enumerate(((1, 4, 7), (2, 5, 8))):
        v1 = joints_local_m[k] - joints_local_m[h]
        v2 = joints_local_m[a] - joints_local_m[k]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1e-6 and n2 > 1e-6:
            c = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
            out[s] = math.acos(c)
    return out


def retarget_episode_gmr_mhe(skeletons: list[Skeleton3D], *, spec: RobotSpec) -> dict:
    """Causal per-frame GmrMheRetargeter (Route 1) pass matching retarget_episode's stream dict."""
    from ..retargeting.gmr_mhe import GmrMheRetargeter
    rt = GmrMheRetargeter(spec=spec)
    rt.reset()
    q36, dq35, t, st = [], [], [], []
    for sk in skeletons:
        ref = rt.step(sk)
        q36.append(ref.to_q36())
        dq35.append(ref.to_dq35())
        t.append(float(ref.t_capture_s))
        st.append(str(ref.status))
    q36_a = np.asarray(q36, dtype=np.float64)
    dq35_a = np.asarray(dq35, dtype=np.float64)
    t_a = np.asarray(t, dtype=np.float64)
    st_a = np.asarray(st)
    valid = np.isin(st_a, VALID_TRACKING_STATUS) & np.all(np.isfinite(q36_a), axis=1) & np.all(np.isfinite(dq35_a), axis=1)
    return {"q36": q36_a, "dq35": dq35_a, "t": t_a, "valid": valid, "status": st_a, "scale": rt.scale}


def retarget_episode_smpl(
    skeletons: list[Skeleton3D],
    smpl_cfg: dict | None = None,
    *,
    v2: bool = False,
    output_shape_mode: str | None = None,
) -> dict:
    """Causal per-frame SmplIkRetargeter / SmplIkV2Retargeter pass returning SmplReference stream + timing diagnostics."""
    rt = SmplIkV2Retargeter(smpl_cfg, output_shape_mode=output_shape_mode) if v2 else SmplIkRetargeter(smpl_cfg)
    rt.reset()
    refs: list[SmplReference] = []
    solve_ms: list[float] = []
    total_ms: list[float] = []
    costs: list[float] = []
    scales: list[float] = []
    for sk in skeletons:
        ref = rt.step(sk)
        refs.append(ref)
        if rt.last_diagnostics.status == "tracking":
            cal = rt.calibration.result
            if cal is not None:
                scales.append(float(cal.human_leg_length_m))
            solve_ms.append(rt.last_diagnostics.solve_ms)
            total_ms.append(rt.last_diagnostics.total_ms)
            costs.append(rt.last_diagnostics.ik_cost)
    t = np.asarray([float(r.t_capture_s) for r in refs], dtype=np.float64)
    st = np.asarray([r.status for r in refs])
    valid = np.isin(st, VALID_TRACKING_STATUS)
    return {
        "references": refs,
        "t": t,
        "valid": valid,
        "status": st,
        "retargeter": rt,
        "human_leg_m": float(np.median(scales)) if scales else None,
        "betas_norm": float(np.linalg.norm(rt.betas)),
        "solve_ms_p50": round(float(np.percentile(solve_ms, 50)), 2) if solve_ms else math.nan,
        "solve_ms_p95": round(float(np.percentile(solve_ms, 95)), 2) if solve_ms else math.nan,
        "total_ms_p50": round(float(np.percentile(total_ms, 50)), 2) if total_ms else math.nan,
        "ik_cost_med": round(float(np.median(costs)), 4) if costs else math.nan,
    }


def evaluate_smpl_path_episode(
    stream: dict,
    *,
    ctrl_cfg: dict,
    policy_cfg: dict,
    spec: RobotSpec,
    xml: Path,
    policy: SonicPolicy,
    gmr_scale: float | None = None,
    plant_variant: str = "wrist_implicit_damping",
    traces_out: dict | None = None,
) -> dict:
    """Closed-loop 50 Hz SmplPathSchedule + TargetSlewLimiter + SonicPolicy(encoder_mode='smpl') + TwistPlant.

    traces_out (optional dict, diagnostics only): filled with the per-tick arrays the metrics are computed from
    (t, pelvis_pos, ref_root_pos (human scale), tilt_deg, q29, ref_knee, ref_ankle_z, foot_contact, fallback_status,
    start_s); it does not change the run or its metrics."""
    valid = stream["valid"]
    if not valid.any():
        return {"completed": False, "survived_primary": False, "error": "no_tracked_frames"}
    k0 = int(np.flatnonzero(valid)[0])
    sub = {
        "t": stream["t"][k0:],
        "references": stream["references"][k0:],
        "valid": stream["valid"][k0:],
    }
    r0: SmplReference = sub["references"][0]
    rt: SmplIkRetargeter = stream["retargeter"]
    stance_ref = rt.neutral_standing_reference(
        root_xy=(float(r0.root_pos_m[0]), float(r0.root_pos_m[1])),
        yaw_rad=yaw_from_quat_wxyz(r0.root_quat_wxyz),
        status="stance",
        source="stance",
    )
    sched = SmplPathSchedule(sub, stance_ref, ctrl_cfg, hold_s=1.0, blend_s=1.0)
    plant = TwistPlant(xml, policy_cfg, spec, variant=plant_variant)
    init_pos = [float(r0.root_pos_m[0]), float(r0.root_pos_m[1]), float(policy_cfg["sim"]["initial_root_pos_m"][2])]
    plant.reset(init_pos, heading_quat_wxyz(r0.root_quat_wxyz), initial_joints(policy_cfg, spec))
    policy.reset()
    target_filter = slew_filter(ctrl_cfg)

    names = {b: (plant.model.body(b).name or "") for b in plant.foot_bodies}
    foot_ids = tuple(next(b for b, n in names.items() if n.startswith(side)) for side in ("left", "right"))

    dt_pol = float(policy.control_dt_s)
    n_sub = int(round(dt_pol / plant.dt))
    n_steps = int(round(sched.duration_s / dt_pol))

    ts: list[float] = []
    q29_phys: list[np.ndarray] = []
    pelvis_pos: list[np.ndarray] = []
    ref_root_pos: list[np.ndarray] = []
    ref_ankle_z: list[np.ndarray] = []
    ref_knee_2: list[np.ndarray] = []
    tilts_deg: list[float] = []
    foot_contact: list[tuple[bool, bool]] = []
    step_ms: list[float] = []

    fall_s: float | None = None
    fall_reason: str | None = None
    k_stop: int | None = None

    for k in range(n_steps):
        tau = k * dt_pol
        # Record simulator foot floor contact BEFORE stepping (matches FootProbe)
        d, floor = plant.data, plant.floor_geom
        con = [False, False]
        for ci in range(d.ncon):
            c = d.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if floor in (g1, g2):
                body = int(plant.model.geom_bodyid[g2 if g1 == floor else g1])
                for s, fb in enumerate(foot_ids):
                    if body == fb:
                        con[s] = True
        foot_contact.append((con[0], con[1]))

        state = plant.read_state(tau)
        ref, _ = sched(tau, k)

        t0 = time.perf_counter()
        target = policy.step(state, ref)
        step_ms.append(1e3 * (time.perf_counter() - t0))
        if target_filter is not None:
            target = target_filter(target, tau)
        plant.step_pd(target, policy.kp, policy.kd, n_sub)

        p_pos, p_quat = plant.pelvis_pose()
        tilt = math.degrees(tilt_rad_from_quat_wxyz(p_quat))
        ts.append(tau)
        q29_phys.append(state.q.copy())
        pelvis_pos.append(p_pos.copy())
        ref_root_pos.append(ref.root_pos_m.copy())
        jw = ref.joints_world_m()
        ref_ankle_z.append(np.array([jw[7, 2], jw[8, 2]], dtype=np.float64))
        ref_knee_2.append(smpl_knee_angles_rad(ref.joints_local_m))
        tilts_deg.append(tilt)

        if fall_s is None:
            nf = plant.non_foot_floor_contact()
            if nf is not None:
                fall_s = tau
                fall_reason = f"non_foot_floor_contact:{nf}"
                k_stop = k + int(round(0.5 / dt_pol))
            elif tilt >= TILT_LIMIT_DEG:
                fall_s = tau
                fall_reason = f"tilt>={TILT_LIMIT_DEG:.0f}deg"
                k_stop = k + int(round(0.5 / dt_pol))
        if k_stop is not None and k >= k_stop:
            break

    t_arr = np.asarray(ts, dtype=np.float64)
    q_arr = np.asarray(q29_phys, dtype=np.float64)
    p_arr = np.asarray(pelvis_pos, dtype=np.float64)
    r_arr = np.asarray(ref_root_pos, dtype=np.float64)
    rz_arr = np.asarray(ref_ankle_z, dtype=np.float64)
    rk_arr = np.asarray(ref_knee_2, dtype=np.float64)
    tilt_arr = np.asarray(tilts_deg, dtype=np.float64)
    fb_arr = np.asarray(sched.fallback_status[: t_arr.size])

    m_ev = t_arr >= sched.start_s
    root_phys = p_arr[m_ev]
    root_ref = r_arr[m_ev]
    phys_path = float(np.sum(np.linalg.norm(np.diff(root_phys[:, :2], axis=0), axis=1))) if root_phys.shape[0] > 1 else 0.0
    phys_net = float(np.linalg.norm(root_phys[-1, :2] - root_phys[0, :2])) if root_phys.shape[0] > 1 else 0.0
    human_path = float(np.sum(np.linalg.norm(np.diff(root_ref[:, :2], axis=0), axis=1))) if root_ref.shape[0] > 1 else 0.0
    human_net = float(np.linalg.norm(root_ref[-1, :2] - root_ref[0, :2])) if root_ref.shape[0] > 1 else 0.0
    # Path denominators are the G1-scaled operator travel (robot leg / human leg, operator calibration). GMR's value is
    # used when it exists (same number as before); the GMR retargeter reports None when its calibration restarted
    # before the episode ended (seq2_up / seq2_sp), and until 2026-11-20 this fell back to 1.0, i.e. the UNSCALED human
    # path, which understated path_ratio / net_ratio of those episodes by the scale (~0.8). Fallback now: G1 leg
    # length / the operator leg length (median over the SMPL retargeter's own tracking frames, same
    # OperatorCalibration rules), which is the definition of GMR's scale.
    human_leg = stream.get("human_leg_m")
    own_scale = (g1_leg_length_m() / float(human_leg)) if human_leg else None
    if gmr_scale is not None and math.isfinite(gmr_scale) and gmr_scale > 0.0:
        scale_eff, scale_source = float(gmr_scale), "gmr"
    elif own_scale is not None and math.isfinite(own_scale) and own_scale > 0.0:
        scale_eff, scale_source = float(own_scale), "smpl_calibration"
    else:
        scale_eff, scale_source = 1.0, "none"
    scaled_path = scale_eff * human_path
    scaled_net = scale_eff * human_net

    jnames = [spec.joint_names[i] for i in policy.policy_sdk_idx]
    body_idx = [k for k, n in enumerate(jnames) if "wrist" not in n]
    hf = windowed_hf_rms(q_arr[m_ev][:, body_idx], 50.0, 0.5, 5.0) if m_ev.sum() >= 25 else np.zeros(0)
    lk_i, rk_i = jnames.index("left_knee_joint"), jnames.index("right_knee_joint")
    if m_ev.sum() >= 5:
        knee_rom = float(0.5 * ((np.percentile(q_arr[m_ev, lk_i], 95) - np.percentile(q_arr[m_ev, lk_i], 5)) +
                                (np.percentile(q_arr[m_ev, rk_i], 95) - np.percentile(q_arr[m_ev, rk_i], 5))))
    else:
        knee_rom = 0.0

    # Cross-correlation lag on mean-centered [left_knee, right_knee] between SMPL ref knees and physical G1 knees
    m_gait = m_ev if fall_s is None else m_ev & (t_arr < fall_s - 0.2)
    lag_s = 0.0
    if m_gait.sum() >= 50:
        max_lag = max(0.5, float(policy.preview_s) + 0.5)
        rk_c = rk_arr[m_gait] - np.mean(rk_arr[m_gait], axis=0, keepdims=True)
        qk_c = q_arr[m_gait][:, [lk_i, rk_i]] - np.mean(q_arr[m_gait][:, [lk_i, rk_i]], axis=0, keepdims=True)
        lag_s, _ = best_lag(rk_c, qk_c, 1.0 / dt_pol, max_lag_s=max_lag)
        ref_air = np.stack([air_from_height(rz_arr[:, s], m_gait) for s in range(2)], axis=1)
        phys_air = ~np.asarray(foot_contact, dtype=bool)[: t_arr.size]
        gait = gait_fidelity(ref_air, phys_air, dt_pol, eval_mask=m_gait, lag_s=lag_s)
    else:
        gait = None

    survived = fall_s is None
    m_tilt = m_ev if m_ev.any() else np.ones(tilt_arr.size, dtype=bool)
    if traces_out is not None:
        traces_out.update(t=t_arr, pelvis_pos=p_arr, ref_root_pos=r_arr, tilt_deg=tilt_arr, q29=q_arr, ref_knee=rk_arr,
                          ref_ankle_z=rz_arr, foot_contact=np.asarray(foot_contact, dtype=bool)[: t_arr.size],
                          fallback_status=fb_arr.astype("U24"), start_s=float(sched.start_s))
    return {
        "mode": "smpl_path",
        "path_scale": round(scale_eff, 4),
        "path_scale_source": scale_source,
        "completed": survived,
        "survived_primary": survived,
        "fall_s": round(fall_s, 3) if fall_s is not None else None,
        "fall_reason": fall_reason,
        "track_share": round(float(np.mean(fb_arr[m_ev] == "tracking")) if m_ev.any() else 0.0, 3),
        "human_net_m": round(human_net, 3),
        "human_path_m": round(human_path, 3),
        "ref_net_m": round(scaled_net, 3),
        "phys_net_m": round(phys_net, 3),
        "net_ratio": round(phys_net / max(scaled_net, 1e-6), 3) if scaled_net > 1e-3 else 0.0,
        "ref_path_m": round(scaled_path, 3),
        "phys_path_m": round(phys_path, 3),
        "path_ratio": round(phys_path / max(scaled_path, 1e-6), 3) if scaled_path > 1e-3 else 0.0,
        "phys_over_human_path": round(phys_path / max(human_path, 1e-6), 3) if human_path > 1e-3 else 0.0,
        "knee_rom_rad": round(knee_rom, 3),
        "lag_ms": round(1e3 * lag_s, 1),
        "tilt_p95_deg": round(float(np.percentile(tilt_arr[m_tilt], 95)), 2) if tilt_arr.size else math.nan,
        "tilt_max_deg": round(float(np.max(tilt_arr[m_tilt])), 2) if tilt_arr.size else math.nan,
        "shake_p50_deg": round(float(np.degrees(np.median(hf))), 3) if hf.size else math.nan,
        "shake_p95_deg": round(float(np.degrees(np.percentile(hf, 95))), 3) if hf.size else math.nan,
        "gait": gait,
        "smpl_solve_ms_p50": stream["solve_ms_p50"],
        "smpl_solve_ms_p95": stream["solve_ms_p95"],
        "policy_step_ms_p50": round(float(np.percentile(step_ms, 50)), 2) if step_ms else math.nan,
    }


VARIANTS: dict[str, dict] = {
    "gmr_sonic_v11": {
        "kind": "gmr", "cfg_name": "wbc_sonic", "encoder_mode": "g1", "preview_s": 0.25,
    },
    "gmr_sonic_lowlat": {
        "kind": "gmr", "cfg_name": "wbc_sonic_lowlat", "encoder_mode": "g1", "preview_s": 0.18,
    },
    "smpl_sonic_v11": {
        "kind": "smpl", "cfg_name": "wbc_sonic", "encoder_mode": "smpl", "preview_s": 0.18,
        "output_shape_mode": "fitted_beta",
    },
    "smpl_sonic_lowlat": {
        "kind": "smpl", "cfg_name": "wbc_sonic_lowlat", "encoder_mode": "smpl", "preview_s": 0.06,
        "output_shape_mode": "fitted_beta",
    },
    "smpl_sonic_lowlat_p0": {
        "kind": "smpl", "cfg_name": "wbc_sonic_lowlat", "encoder_mode": "smpl", "preview_s": 0.0,
        "output_shape_mode": "fitted_beta",
    },
    "smpl_sonic_lowlat_neutral": {
        "kind": "smpl", "cfg_name": "wbc_sonic_lowlat", "encoder_mode": "smpl", "preview_s": 0.06,
        "output_shape_mode": "neutral_beta",
    },
    "smpl_sonic_v11_neutral": {
        "kind": "smpl", "cfg_name": "wbc_sonic", "encoder_mode": "smpl", "preview_s": 0.18,
        "output_shape_mode": "neutral_beta",
    },
    # 2026-11-22: Three validated 2-view anisotropic MHE routes
    "gmr_mhe_sonic_v11": {
        "kind": "gmr_mhe", "cfg_name": "wbc_sonic", "encoder_mode": "g1", "preview_s": 0.25,
    },
    "smpl_v2_sonic_lowlat_neutral": {
        "kind": "smpl_v2", "cfg_name": "wbc_sonic_lowlat", "encoder_mode": "smpl", "preview_s": 0.06,
        "output_shape_mode": "neutral_beta",
    },
    "smpl_v2_sonic_v11": {
        "kind": "smpl_v2", "cfg_name": "wbc_sonic", "encoder_mode": "smpl", "preview_s": 0.18,
        "output_shape_mode": "fitted_beta",
    },
}


def run_benchmark(
    episodes: tuple[str, ...] = DEFAULT_PATH_EPISODES,
    variant_names: tuple[str, ...] = ("gmr_sonic_v11", "gmr_sonic_lowlat", "smpl_sonic_v11", "smpl_sonic_lowlat"),
) -> dict:
    spec = load_robot_spec("robot_g1_29dof")
    base_ctrl_cfg = load_config("wbc_controller")

    # Cache retargeted streams per episode so we don't recompute GMR or SMPL-IK needlessly
    sk_cache = {ep: load_episode_skeletons(ep) for ep in episodes}
    gmr_cache: dict[str, dict] = {}
    gmr_mhe_cache: dict[str, dict] = {}
    smpl_cache: dict[tuple[str, str, str], dict] = {}

    need_gmr = True  # also gives gmr_scale for consistent G1-scaled path denominator
    for ep in episodes:
        if need_gmr:
            gmr_cache[ep] = retarget_episode(sk_cache[ep], spec=spec)

    results: dict[str, dict] = {}
    for vname in variant_names:
        vspec = VARIANTS[vname]
        pol_cfg = load_config(vspec["cfg_name"])
        xml, _ = prepare_sim_assets(pol_cfg)
        policy = SonicPolicy(cfg=pol_cfg, encoder_mode=vspec["encoder_mode"], preview_s=vspec["preview_s"])
        adapted_ctrl = bind_policy_controller_config(base_ctrl_cfg, policy, spec=spec)

        ep_rows: dict[str, dict] = {}
        print(f"\n=== Variant: {vname} (cfg={vspec['cfg_name']}, mode={vspec['encoder_mode']}, preview_s={policy.preview_s}) ===")
        print(f"  {'episode':15s} {'surv':4s} {'pathR':6s} {'netR':6s} {'tilt95':6s} {'shk95':6s} {'lagms':6s} {'refSw':5s} {'lift':5s} {'shrt':5s} {'xtra':5s} {'miss':5s} {'fall':12s}")
        for ep in episodes:
            if vspec["kind"] in ("gmr", "gmr_mhe"):
                if vspec["kind"] == "gmr_mhe":
                    if ep not in gmr_mhe_cache:
                        gmr_mhe_cache[ep] = retarget_episode_gmr_mhe(sk_cache[ep], spec=spec)
                    stream_gmr = gmr_mhe_cache[ep]
                else:
                    stream_gmr = gmr_cache[ep]
                row = evaluate_path_episode(
                    stream_gmr,
                    ctrl_cfg=adapted_ctrl,
                    twist_cfg=pol_cfg,
                    spec=spec,
                    xml=xml,
                    policy=policy,
                    plant_variant="wrist_implicit_damping",
                    default_ref_fn=lambda root_xy=(0.0, 0.0), yaw_rad=0.0, _c=pol_cfg: sonic_default_ref(
                        root_xy=root_xy, yaw_rad=yaw_rad, cfg=_c
                    ),
                )
            else:
                smode = vspec["output_shape_mode"]
                is_v2 = vspec["kind"] == "smpl_v2"
                ckey = (ep, vspec["kind"], smode)
                if ckey not in smpl_cache:
                    if is_v2:
                        smpl_cache[ckey] = retarget_episode_smpl(sk_cache[ep], v2=True, output_shape_mode=smode)
                    else:
                        scfg = resolve_smpl_ik_config()
                        scfg["output_shape_mode"] = smode
                        smpl_cache[ckey] = retarget_episode_smpl(sk_cache[ep], scfg, v2=False)
                row = evaluate_smpl_path_episode(
                    smpl_cache[ckey],
                    ctrl_cfg=adapted_ctrl,
                    policy_cfg=pol_cfg,
                    spec=spec,
                    xml=xml,
                    policy=policy,
                    gmr_scale=gmr_cache[ep].get("scale"),
                    plant_variant="wrist_implicit_damping",
                )
            row["operator_xy"] = operator_xy_summary(sk_cache[ep])
            ep_rows[ep] = row
            g = row.get("gait") or {}
            print(
                f"  {ep:15s} {'YES' if row['survived_primary'] else 'NO':4s} "
                f"{row.get('path_ratio', 0.0):6.2f} {row.get('net_ratio', 0.0):6.2f} "
                f"{row.get('tilt_p95_deg', math.nan):6.1f} {row.get('shake_p95_deg', math.nan):6.2f} "
                f"{row.get('lag_ms', math.nan):6.0f} "
                f"{g.get('ref_swings', 0):5d} {g.get('liftoffs', 0):5d} {g.get('short_liftoffs', 0):5d} "
                f"{g.get('extra_liftoffs', 0):5d} {g.get('missed_ref_swings', 0):5d} "
                f"{str(row.get('fall_s') or '-'):12s}"
            )

        # Aggregate summary across episodes
        surv_n = sum(1 for r in ep_rows.values() if r["survived_primary"])
        surv_rows = [r for r in ep_rows.values() if r["survived_primary"]]
        g_rows = [r["gait"] for r in ep_rows.values() if r.get("gait")]
        agg = {
            "survived": f"{surv_n}/{len(episodes)}",
            "survived_count": surv_n,
            "total_episodes": len(episodes),
            "mean_path_ratio_survived": round(float(np.mean([r["path_ratio"] for r in surv_rows])), 3) if surv_rows else math.nan,
            "mean_tilt_p95_survived": round(float(np.mean([r["tilt_p95_deg"] for r in surv_rows])), 2) if surv_rows else math.nan,
            "mean_shake_p95_survived": round(float(np.mean([r["shake_p95_deg"] for r in surv_rows])), 3) if surv_rows else math.nan,
            "mean_lag_ms_survived": round(float(np.mean([r["lag_ms"] for r in surv_rows])), 1) if surv_rows else math.nan,
            "sum_ref_swings": int(sum(g["ref_swings"] for g in g_rows)),
            "sum_liftoffs": int(sum(g["liftoffs"] for g in g_rows)),
            "sum_short_liftoffs": int(sum(g["short_liftoffs"] for g in g_rows)),
            "sum_extra_liftoffs": int(sum(g["extra_liftoffs"] for g in g_rows)),
            "sum_missed_ref_swings": int(sum(g["missed_ref_swings"] for g in g_rows)),
        }
        print(
            f"  --> AGG {vname}: surv={agg['survived']} pathR={agg['mean_path_ratio_survived']:.3f} "
            f"tilt95={agg['mean_tilt_p95_survived']:.1f}deg shk95={agg['mean_shake_p95_survived']:.3f}deg "
            f"lag={agg['mean_lag_ms_survived']:.0f}ms  "
            f"swings={agg['sum_ref_swings']} lift={agg['sum_liftoffs']} short={agg['sum_short_liftoffs']} "
            f"extra={agg['sum_extra_liftoffs']} miss={agg['sum_missed_ref_swings']}"
        )
        results[vname] = {"spec": vspec, "aggregate": agg, "episodes": ep_rows}

    return {
        "schema_version": 1,
        "scope": "SIMULATION ONLY (MuJoCo TwistPlant 1 ms PGS wrist_implicit_damping)",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "episodes": list(episodes),
        "variants": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Closed-loop MuJoCo benchmark: SMPL-IK + SONIC Mode 2 vs GMR + SONIC Mode 0")
    ap.add_argument("--episodes", nargs="+", default=list(DEFAULT_PATH_EPISODES))
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["gmr_sonic_v11", "gmr_sonic_lowlat", "smpl_sonic_v11", "smpl_sonic_lowlat"],
        choices=sorted(VARIANTS.keys()),
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    summary = run_benchmark(tuple(args.episodes), tuple(args.variants))
    out_path = args.out or (output_dir("smpl_sonic_benchmark") / "summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote benchmark summary -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
