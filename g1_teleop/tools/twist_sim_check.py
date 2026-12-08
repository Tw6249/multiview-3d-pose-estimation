"""MuJoCo sim2sim fidelity check of the TWIST adapter on TWIST's OWN plant (重构方案 §5.1, M1). SIMULATION ONLY.

Purpose: validate wbc_deploy/policies/twist.py (observation, history, action and wrist rules, gains) by running it the
  way TWIST's deploy_real/server_low_level_g1_sim.py runs its policy: MJCF g1_sim2sim_with_wrist_roll.xml (1 ms PGS),
  PD at every physics step with TWIST's stiffness / damping / torque limits, policy every 20 steps (50 Hz). This checks
  the adapter only; the later SONIC vs TWIST comparison must use one shared plant with identical physics.
Input   assets twist_general_tracker_onnx (policy), twist_mjcf_sim2sim_wrist_roll + twist_g1_meshes (plant, copied
        unchanged into outputs/g1_teleop/twist/sim_assets/, every copy hash-checked), replay_refs_raw (case c).
Cases   (a) twist_example_motion: the TWIST repository ships no motion file (README step 4: the dataset is a separate
            Google-Drive download, not fetched) -> recorded as skipped with that reason.
        (b) default_stand: constant TWIST idle reference DEFAULT_MIMIC_OBS_G1 (data_utils/params.py:4-18).
        (c) replay:<segment>: g1_teleop recorded references (eval.datasets.load_replay_refs, ~30 Hz, 29-DoF SDK
            order). Velocities are CAUSAL finite differences of the reference: v_k = (p_k - p_{k-1}) / (t_k - t_{k-1})
            in W, omega_k = rotvec(R_{k-1}^T R_k) / (t_k - t_{k-1}) in the pelvis frame (first order), joint velocity
            likewise; sample 0 gets zeros. --vel-mode box5 averages the last 5 differences (TWIST's legacy teleop
            window, server_motion_optitrack_v2 (legacy).py qdot_window_size = 5), zero sets all velocities to 0 (what
            the 2026-11-11 live runs published, '--dq-filter zero'). TWIST trains with centred 19-tap smoothed
            velocities (motion_lib_pkl.py:74-83), so raw 30 Hz differences are noisier than anything seen in
            training. The 50 Hz policy reads the newest reference sample (zero-order hold, no interpolation, no
            lookahead unless --lookahead-s); schedule: 1 s default reference, 1 s linear / slerp blend to the first
            replay frame (TWIST legacy safe_transition 1.0 s), then the replay. Metrics use the replay part only.
Initial state: TWIST sim start pose (server_low_level_g1_sim.py:142-151: pelvis z 0.793 m, shoulder roll +-0.2) but
  level with the heading of the first reference frame (TWIST's own [0, 0, 0, 1] is a 180 deg yaw; the policy never
  observes the robot yaw, so only the reported yaw / xy errors depend on this choice).
Robot observation: RobotState from the plant's sensors only (q, dq of the 25 hinge joints, wrist pitch / yaw = 0 as
  they are welded in this MJCF; pelvis framequat 'orientation' and gyro 'angular-velocity'). Simulator ground truth
  (pelvis pose, contacts) is used for metrics only, never fed to the policy.
Metrics (summary.json): survival under two criteria (primary: no floor contact by a non-foot body and pelvis tilt
  < 45 deg; legacy g1_imitation S6 rule: pelvis z > 0.45 m and tilt < 45 deg, which a tracked deep squat can violate),
  pelvis tilt max / p95 (deg), joint tracking RMSE of the 23 driven joints at zero and at the best lag in
  [0, max_lag] (eval.metrics.best_lag, 50 Hz grid, pre-fall samples only) with per-group values, pelvis height error,
  yaw and xy drift, torque-saturation fraction, policy step ms (eval.metrics.latency_summary) and the real-time factor.
Plant variant: "twist" (default) is TWIST's plant unchanged. Measured 2026-11-11: in it the two wrist-roll joints
  chatter (no armature, joint-space inertia ~3.7e-4 kg m^2, kd = 1: explicit damping unstable at dt = 1 ms), their
  torque saturates most of the time and they sit ~0.7 rad off target. "wrist_implicit_damping" is a DIAGNOSTIC
  deviation (wrist-roll kd moved into MuJoCo's implicitly integrated joint damping) to measure how much that artefact
  matters; its results are labelled and never replace the "twist" ones.
Units: m, s, rad (tilt in deg); time base = simulated seconds; policy ms = host wall time (shared machine, indicative).
Failure behaviour: missing assets raise AssetMissing, a hash mismatch AssetHashMismatch; a policy ValueError ends the
  case and is reported as an error (never masked); a fall ends the case 0.5 s later. "survived" requires the whole
  requested duration to have been simulated.
Verification: tests/test_twist_sim.py runs this plant next to a literal numpy transcription of TWIST's own loop
  (observation and PD targets agree to float32 rounding), checks the sensor-level state, the causal velocity rule and
  a 3 s stand.
Usage (repository root):
  outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.twist_sim_check [--cases default_stand,replay]
      [--segments pt3299,pt18265,dz8011] [--vel-mode raw|box5|zero] [--history-init zeros|training]
      [--wrist-roll reference|zero] [--stand-s 30] [--max-replay-s 0 (all)] [--lookahead-s 0]
      [--plant-variant twist|wrist_implicit_damping] [--run-name NAME]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..assets import asset_path, output_dir, sha256_file
from ..config import load_config
from ..contracts.conventions import (
    heading_quat_wxyz, matrix_from_quat_wxyz, quat_normalize_wxyz, quat_wxyz_from_rotation, rotation_from_quat_wxyz,
    tilt_rad_from_quat_wxyz, yaw_from_quat_wxyz,
)
from ..contracts.messages import N_JOINTS, RobotReference, RobotState
from ..eval.metrics import best_lag, latency_summary

FOOT_BODY_TOKEN = "ankle_roll"
TILT_LIMIT_DEG = 45.0
LEGACY_MIN_PELVIS_Z_M = 0.45
SKIPPED_EXAMPLE_REASON = ("TWIST@42d8c134 ships no motion file: README step 4 points to a separate Google-Drive dataset "
                          "(not downloaded); legged_gym/motion_data_configs/twist_dataset.yaml lists only paths on the "
                          "author's machine")


def _sim_cfg(cfg: dict) -> dict:
    """Return the MuJoCo sim block from either wbc_twist ('twist_sim') or wbc_twist2 ('sim')."""
    return cfg["sim"] if "sim" in cfg else cfg["twist_sim"]


# ---- plant assets ---------------------------------------------------------------------------------------------------
def prepare_sim_assets(cfg: dict | None = None) -> tuple[Path, dict]:
    """Copy the policy's MJCF and meshes unchanged into outputs/g1_teleop/{twist|twist2}/sim_assets/."""
    cfg = cfg or load_config("wbc_twist")
    src_xml = asset_path(cfg["assets"]["mjcf"])                    # sha256-checked
    src_meshes = asset_path(cfg["assets"]["meshes"])
    dst = output_dir("twist2" if "sim" in cfg else "twist", "sim_assets")
    root = ET.parse(src_xml).getroot()
    compiler = root.find("compiler")
    meshdir = (compiler.get("meshdir") if compiler is not None else None) or "."
    files = sorted({m.get("file") for m in root.iter("mesh") if m.get("file")})
    (dst / meshdir).mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in files:
        s = src_meshes / name
        d = dst / meshdir / name
        if not d.exists() or sha256_file(d) != sha256_file(s):
            shutil.copy2(s, d)
        hashes[name] = sha256_file(d)
        if hashes[name] != sha256_file(s):
            raise RuntimeError(f"mesh copy {d} differs from its source")
    dst_xml = dst / src_xml.name
    shutil.copy2(src_xml, dst_xml)
    if sha256_file(dst_xml) != sha256_file(src_xml):
        raise RuntimeError("MJCF copy differs from its source")
    return dst_xml, {"mjcf": src_xml.name, "mjcf_sha256": sha256_file(dst_xml), "meshdir": meshdir,
                     "n_meshes": len(files), "mesh_sha256": hashes}


# ---- plant ------------------------------------------------------------------------------------------------------------
PLANT_VARIANTS = ("twist", "wrist_implicit_damping")


class TwistPlant:
    """TWIST's MuJoCo sim2sim plant with its PD law (server_low_level_g1_sim.py:91, :152-172, :302-307).

    variant "twist" (default) reproduces TWIST exactly. "wrist_implicit_damping" is a DIAGNOSTIC deviation: the two
    wrist-roll joints get their kd as MuJoCo joint damping (integrated implicitly by the Euler integrator) instead of
    the explicit -kd dq term, because in TWIST's MJCF the wrist roll has no armature (joint-space inertia ~3.7e-4
    kg m^2) and kd = 1 makes the explicit damping unstable at dt = 1 ms (2 M / kd ~ 0.73 ms < dt). Results of the
    variant must be labelled as such; it changes the plant, not the policy.
    """

    def __init__(self, xml_path: Path, cfg: dict, spec, variant: str = "twist") -> None:
        import mujoco

        if variant not in PLANT_VARIANTS:
            raise ValueError(f"plant variant {variant!r} not in {PLANT_VARIANTS}")
        self._mj = mujoco
        self.variant = variant
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        sim = _sim_cfg(cfg)
        self.model.opt.timestep = float(sim["sim_dt_s"])           # TWIST sets it explicitly (SIM:91)
        self.data = mujoco.MjData(self.model)
        self.spec = spec
        self.dt = float(self.model.opt.timestep)
        names = list(sim["mjcf_joint_order"])
        self.joint_names = names
        jids = [self.model.joint(n).id for n in names]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids], dtype=np.int64)
        self.vadr = np.array([self.model.jnt_dofadr[j] for j in jids], dtype=np.int64)
        self.sdk_idx = spec.indices(names)                          # SDK index of each MJCF joint
        self.explicit_kd_mask = np.ones(len(names))
        if variant == "wrist_implicit_damping":
            for i, n in enumerate(names):
                if "wrist" in n:
                    self.model.dof_damping[self.vadr[i]] = float(sim["damping"][i])
                    self.explicit_kd_mask[i] = 0.0
        act_joint = [int(self.model.actuator_trnid[i, 0]) for i in range(self.model.nu)]
        if act_joint != jids:
            raise ValueError("MJCF actuator order differs from sim.mjcf_joint_order")
        self.tau_limit = np.array(sim["torque_limits_nm"], dtype=np.float64)
        self.twist_kp = np.array(sim["stiffness"], dtype=np.float64)
        self.twist_kd = np.array(sim["damping"], dtype=np.float64)
        self._s_quat = self._sensor_slice("orientation", 4)
        self._s_gyro = self._sensor_slice("angular-velocity", 3)
        self.floor_geom = self.model.geom("floor").id
        foot_bodies = [b for b in range(self.model.nbody) if FOOT_BODY_TOKEN in (self.model.body(b).name or "")]
        self.foot_bodies = set(foot_bodies)
        self.pelvis_body = self.model.body("pelvis").id
        self.n_sat_steps = np.zeros(len(names), dtype=np.int64)
        self.n_steps = 0

    def _sensor_slice(self, name: str, dim: int) -> slice:
        sid = self.model.sensor(name).id
        adr = int(self.model.sensor_adr[sid])
        if int(self.model.sensor_dim[sid]) != dim:
            raise ValueError(f"sensor {name} has dim {self.model.sensor_dim[sid]}")
        return slice(adr, adr + dim)

    def reset(self, root_pos, root_quat_wxyz, q29) -> None:
        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = np.asarray(root_pos, dtype=np.float64)
        self.data.qpos[3:7] = quat_normalize_wxyz(root_quat_wxyz)
        self.data.qpos[self.qadr] = np.asarray(q29, dtype=np.float64)[self.sdk_idx]
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)
        self.n_sat_steps[:] = 0
        self.n_steps = 0

    def read_state(self, t_s: float) -> RobotState:
        """Sensor-level state: joints (welded wrist pitch / yaw reported as 0), pelvis IMU quaternion and gyro."""
        q = np.zeros(N_JOINTS)
        dq = np.zeros(N_JOINTS)
        q[self.sdk_idx] = self.data.qpos[self.qadr]
        dq[self.sdk_idx] = self.data.qvel[self.vadr]
        return RobotState(t_rx_s=float(t_s), q=q, dq=dq, quat_wxyz=self.data.sensordata[self._s_quat].copy(),
                          gyro_body=self.data.sensordata[self._s_gyro].copy())

    def step_pd(self, q_target29: np.ndarray, kp29: np.ndarray, kd29: np.ndarray, n_substeps: int) -> None:
        """TWIST PD (target velocity 0) evaluated at every physics step, torque clipped to TWIST's limits."""
        qt = np.asarray(q_target29, dtype=np.float64)[self.sdk_idx]
        kp = np.asarray(kp29, dtype=np.float64)[self.sdk_idx]
        kd = np.asarray(kd29, dtype=np.float64)[self.sdk_idx] * self.explicit_kd_mask
        for _ in range(n_substeps):
            tau = kp * (qt - self.data.qpos[self.qadr]) - kd * self.data.qvel[self.vadr]
            sat = np.abs(tau) >= self.tau_limit
            self.n_sat_steps += sat
            self.data.ctrl[:] = np.clip(tau, -self.tau_limit, self.tau_limit)
            self._mj.mj_step(self.model, self.data)
        self.n_steps += n_substeps

    # ground truth for metrics only
    def pelvis_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[0:3].copy(), self.data.qpos[3:7].copy()

    def non_foot_floor_contact(self) -> Optional[str]:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.floor_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.floor_geom else g1
            body = int(self.model.geom_bodyid[other])
            if body not in self.foot_bodies:
                return self.model.body(body).name
        return None


# ---- references -------------------------------------------------------------------------------------------------------
def causal_velocities(t: np.ndarray, q36: np.ndarray, mode: str = "raw", window: int = 5) -> tuple:
    """(v_world (N,3), omega_body (N,3), dq (N,29)) from backward differences; see the module docstring."""
    from scipy.spatial.transform import Rotation

    n = t.shape[0]
    v = np.zeros((n, 3))
    w = np.zeros((n, 3))
    dq = np.zeros((n, N_JOINTS))
    if mode == "zero" or n < 2:
        return v, w, dq
    dt = np.diff(t)
    if np.any(dt <= 0.0):
        raise ValueError("reference times must be strictly increasing")
    v[1:] = np.diff(q36[:, 0:3], axis=0) / dt[:, None]
    rots = Rotation.from_quat(np.concatenate([q36[:, 4:7], q36[:, 3:4]], axis=1))     # wxyz -> xyzw
    w[1:] = (rots[:-1].inv() * rots[1:]).as_rotvec() / dt[:, None]
    dq[1:] = np.diff(q36[:, 7:], axis=0) / dt[:, None]
    if mode == "raw":
        return v, w, dq
    if mode != "box5":
        raise ValueError(f"unknown vel mode {mode!r}")

    def causal_mean(x: np.ndarray) -> np.ndarray:
        c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x[1:]]), axis=0)   # sum of differences 1..k
        out = np.zeros_like(x)
        for k in range(1, n):
            lo = max(1, k - window + 1)
            out[k] = (c[k] - c[lo - 1]) / (k - lo + 1)
        return out

    return causal_mean(v), causal_mean(w), causal_mean(dq)


@dataclass
class ReplaySchedule:
    """Policy-time reference: hold the default, blend to the first replay frame, then zero-order-hold replay."""
    t: np.ndarray
    q36: np.ndarray
    vel: tuple
    default_ref: RobotReference
    hold_s: float = 1.0
    blend_s: float = 1.0
    lookahead_s: float = 0.0
    source: str = "replay"

    @property
    def start_s(self) -> float:
        return self.hold_s + self.blend_s

    @property
    def duration_s(self) -> float:
        return self.start_s + float(self.t[-1] - self.t[0])

    def frame(self, k: int, seq: int, t_s: float) -> RobotReference:
        q = self.q36[k]
        return RobotReference(seq=seq, t_capture_s=float(self.t[k]), t_host_publish_s=math.nan,
                              root_pos_m=q[0:3].copy(), root_quat_wxyz=quat_normalize_wxyz(q[3:7]),
                              joint_pos_rad=q[7:].copy(), root_lin_vel_m_s=self.vel[0][k].copy(),
                              root_ang_vel_rad_s=self.vel[1][k].copy(), joint_vel_rad_s=self.vel[2][k].copy(),
                              status="tracking", source=self.source)

    def __call__(self, tau: float, seq: int) -> tuple[RobotReference, int]:
        """(reference, replay index or -1 during hold / blend) at policy time tau (s)."""
        if tau < self.hold_s:
            return self.default_ref, -1
        if tau < self.start_s:
            a = (tau - self.hold_s) / self.blend_s
            return blend_reference(self.default_ref, self.frame(0, seq, tau), a, seq=seq), -1
        t_query = self.t[0] + (tau - self.start_s) + self.lookahead_s
        k = int(np.searchsorted(self.t, t_query, side="right") - 1)
        k = min(max(k, 0), self.t.shape[0] - 1)
        return self.frame(k, seq, tau), k


def blend_reference(a: RobotReference, b: RobotReference, alpha: float, *, seq: int) -> RobotReference:
    """Linear blend of position / joints, slerp of the orientation, zero velocities (alpha in [0, 1])."""
    from scipy.spatial.transform import Rotation, Slerp

    al = float(min(max(alpha, 0.0), 1.0))
    rots = Rotation.concatenate([rotation_from_quat_wxyz(a.root_quat_wxyz), rotation_from_quat_wxyz(b.root_quat_wxyz)])
    q = quat_wxyz_from_rotation(Slerp([0.0, 1.0], rots)([al])[0])
    return RobotReference(seq=seq, t_capture_s=b.t_capture_s, t_host_publish_s=math.nan,
                          root_pos_m=(1 - al) * a.root_pos_m + al * b.root_pos_m, root_quat_wxyz=q,
                          joint_pos_rad=(1 - al) * a.joint_pos_rad + al * b.joint_pos_rad,
                          root_lin_vel_m_s=np.zeros(3), root_ang_vel_rad_s=np.zeros(3),
                          joint_vel_rad_s=np.zeros(N_JOINTS), status="recovering", source=b.source)


# ---- runner -----------------------------------------------------------------------------------------------------------
@dataclass
class CaseResult:
    name: str
    summary: dict
    traces: dict = field(default_factory=dict)


def initial_joints(cfg: dict, spec) -> np.ndarray:
    q = np.zeros(N_JOINTS)
    for name, value in _sim_cfg(cfg)["initial_joint_pos_rad"].items():
        q[spec.index(name)] = float(value)
    return q


def run_case(name: str, policy, plant: TwistPlant, reference_at: Callable[[float, int], tuple], duration_s: float,
             *, eval_start_s: float, init_root_pos, init_root_quat, init_q29, max_lag_s: float = 0.3,
             stop_after_fall_s: float = 0.5, extra: dict | None = None,
             target_filter: Callable[[np.ndarray, float], np.ndarray] | None = None) -> CaseResult:
    """target_filter(q_target (29,), tau) -> q_target: optional post-processing of the policy target before the PD
    plant (tools/vision_to_physics.py passes the controller's TargetSlewLimiter)."""
    dt_pol = float(policy.control_dt_s)
    preview_s = float(getattr(policy, "preview_s", 0.0) or 0.0)
    if preview_s > 0.0:
        max_lag_s = max(float(max_lag_s), preview_s + 0.5)
    n_sub = int(round(dt_pol / plant.dt))
    if n_sub < 1 or abs(n_sub * plant.dt - dt_pol) > 1e-9:
        raise ValueError("policy control_dt_s must be an integer multiple of plant.dt")
    plant.reset(init_root_pos, init_root_quat, init_q29)
    policy.reset()
    n_steps = int(round(duration_s / dt_pol))
    rec = {k: [] for k in ("t", "q23", "ref_q23", "pelvis_pos", "pelvis_quat", "ref_root_pos", "ref_root_quat",
                           "tilt_deg", "step_ms", "raw_abs_max", "replay_idx", "wrist_roll_dq", "wrist_roll_err")}
    first = {"primary_fall_s": None, "primary_reason": None, "legacy_fall_s": None, "legacy_reason": None}
    error = None
    completed = False
    wall0 = time.perf_counter()
    k_stop = None
    for k in range(n_steps):
        tau = k * dt_pol
        state = plant.read_state(tau)
        ref, ridx = reference_at(tau, k)
        t0 = time.perf_counter()
        try:
            target = policy.step(state, ref)
        except ValueError as e:
            error = f"policy ValueError at t={tau:.3f}s: {e}"
            break
        if target_filter is not None:
            target = target_filter(target, tau)
        step_ms = (time.perf_counter() - t0) * 1e3
        pos, quat = plant.pelvis_pose()
        tilt = math.degrees(tilt_rad_from_quat_wxyz(quat))
        rec["t"].append(tau)
        rec["q23"].append(state.q[policy.policy_sdk_idx])
        rec["ref_q23"].append(np.asarray(ref.joint_pos_rad)[policy.policy_sdk_idx])
        rec["pelvis_pos"].append(pos)
        rec["pelvis_quat"].append(quat)
        rec["ref_root_pos"].append(np.asarray(ref.root_pos_m, dtype=np.float64))
        rec["ref_root_quat"].append(np.asarray(ref.root_quat_wxyz, dtype=np.float64))
        rec["tilt_deg"].append(tilt)
        rec["step_ms"].append(step_ms)
        rec["raw_abs_max"].append(float(np.max(np.abs(policy.last_raw_action))))
        rec["replay_idx"].append(ridx)
        rec["wrist_roll_dq"].append(state.dq[policy.wrist_roll_sdk_idx])
        rec["wrist_roll_err"].append(state.q[policy.wrist_roll_sdk_idx] - target[policy.wrist_roll_sdk_idx])
        contact = plant.non_foot_floor_contact()
        if first["primary_fall_s"] is None and (contact is not None or tilt >= TILT_LIMIT_DEG):
            first["primary_fall_s"] = tau
            first["primary_reason"] = f"floor contact by {contact}" if contact else f"tilt {tilt:.1f} deg"
            k_stop = k + int(round(stop_after_fall_s / dt_pol))
        if first["legacy_fall_s"] is None and (pos[2] <= LEGACY_MIN_PELVIS_Z_M or tilt >= TILT_LIMIT_DEG):
            first["legacy_fall_s"] = tau
            first["legacy_reason"] = f"pelvis z {pos[2]:.3f} m" if pos[2] <= LEGACY_MIN_PELVIS_Z_M else f"tilt {tilt:.1f}"
        if k_stop is not None and k >= k_stop:
            break
        plant.step_pd(target, policy.kp, policy.kd, n_sub)
    else:
        completed = True
    wall = time.perf_counter() - wall0
    traces = {k: np.asarray(v) for k, v in rec.items()}
    summary = summarize(traces, policy, plant, eval_start_s=eval_start_s, duration_s=duration_s,
                        falls=first, max_lag_s=max_lag_s, wall_s=wall, error=error, completed=completed)
    if extra:
        summary.update(extra)
    return CaseResult(name=name, summary=summary, traces=traces)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def summarize(tr: dict, policy, plant: TwistPlant, *, eval_start_s: float, duration_s: float, falls: dict,
              max_lag_s: float, wall_s: float, error: Optional[str], completed: bool) -> dict:
    t = tr["t"]
    sim_s = float(t[-1] + policy.control_dt_s) if t.size else 0.0
    out = {"duration_requested_s": duration_s, "simulated_s": sim_s, "eval_start_s": eval_start_s,
           "completed": completed,
           "survived": falls["primary_fall_s"] is None and error is None and completed,
           "survived_legacy_rule": falls["legacy_fall_s"] is None and error is None and completed,
           **falls, "error": error, "wall_s": wall_s, "real_time_factor": sim_s / wall_s if wall_s > 0 else math.nan,
           "policy_step_ms": latency_summary(tr["step_ms"]),
           "raw_action_abs_max": float(np.max(tr["raw_abs_max"])) if t.size else math.nan,
           "raw_action_clip_hits_frac": float(np.mean(tr["raw_abs_max"] >= policy.action_clip)) if t.size else math.nan}
    sat = plant.n_sat_steps / max(1, plant.n_steps)
    out["torque_saturation_frac"] = {"max_joint": plant.joint_names[int(np.argmax(sat))], "max": float(sat.max()),
                                     "mean": float(sat.mean()),
                                     "excluding_wrist_roll_max": float(max(s for n, s in zip(plant.joint_names, sat)
                                                                           if "wrist_roll" not in n)),
                                     "wrist_roll": {n: float(s) for n, s in zip(plant.joint_names, sat)
                                                    if "wrist_roll" in n}}
    if tr.get("wrist_roll_dq") is not None and tr["wrist_roll_dq"].size:
        wdq = tr["wrist_roll_dq"]
        out["wrist_roll_chatter"] = {"dq_abs_p95_rad_s": float(np.percentile(np.abs(wdq), 95)),
                                     "q_err_abs_mean_rad": float(np.mean(np.abs(tr["wrist_roll_err"])))}
    end = t.size if falls["primary_fall_s"] is None else int(np.searchsorted(t, falls["primary_fall_s"]))
    sel = np.flatnonzero((t >= eval_start_s - 1e-9) & (np.arange(t.size) < end))
    out["eval_samples"] = int(sel.size)
    out["eval_window_s"] = [float(t[sel[0]]), float(t[sel[-1]])] if sel.size else None
    if sel.size < 10:
        out["note"] = "fewer than 10 pre-fall samples in the evaluation window; tracking metrics omitted"
        return out
    tilt = tr["tilt_deg"][sel]
    out["tilt_deg"] = {"max": float(tilt.max()), "p95": float(np.percentile(tilt, 95)), "mean": float(tilt.mean())}
    ref, q = tr["ref_q23"][sel], tr["q23"][sel]
    lag, rmse = best_lag(ref, q, fs_hz=1.0 / policy.control_dt_s, max_lag_s=max_lag_s)
    kl = int(round(lag / policy.control_dt_s))
    e = q[kl:] - ref[: ref.shape[0] - kl]
    per_joint = np.sqrt(np.mean(e ** 2, axis=0))
    p_idx_map = {n: k for k, n in enumerate(policy.policy_joint_names)}
    spec_groups = policy.spec.groups
    groups = {
        "legs": [p_idx_map[n] for n in spec_groups["left_leg"] + spec_groups["right_leg"] if n in p_idx_map],
        "waist": [p_idx_map[n] for n in spec_groups["waist"] if n in p_idx_map],
        "arms": [p_idx_map[n] for n in spec_groups["left_arm"] + spec_groups["right_arm"] if n in p_idx_map],
    }
    wrist_idx = [p_idx_map[n] for n in spec_groups["left_wrist"] + spec_groups["right_wrist"] if n in p_idx_map]
    if wrist_idx:
        groups["wrists"] = wrist_idx
    out["joint_rmse_rad"] = {
        "lag0": float(np.sqrt(np.mean((q - ref) ** 2))), "best_lag_s": float(lag), "at_best_lag": float(rmse),
        "groups_at_best_lag": {g: float(np.sqrt(np.mean(e[:, s] ** 2))) for g, s in groups.items()},
        "worst_joint": policy.policy_joint_names[int(np.argmax(per_joint))], "worst_joint_rmse": float(per_joint.max()),
        "max_lag_searched_s": max_lag_s}
    pz, rz = tr["pelvis_pos"][sel, 2], tr["ref_root_pos"][sel, 2]
    out["pelvis_height_m"] = {"rmse_lag0": float(np.sqrt(np.mean((pz - rz) ** 2))),
                              "rmse_at_joint_lag": float(np.sqrt(np.mean((pz[kl:] - rz[: rz.size - kl]) ** 2))),
                              "ref_min": float(rz.min()), "ref_max": float(rz.max()), "sim_min": float(pz.min()),
                              "sim_max": float(pz.max())}
    yaw_s = np.array([yaw_from_quat_wxyz(x) for x in tr["pelvis_quat"][sel]])
    yaw_r = np.array([yaw_from_quat_wxyz(x) for x in tr["ref_root_quat"][sel]])
    dyaw = _wrap(yaw_s - yaw_r)
    dxy = tr["pelvis_pos"][sel, :2] - tr["ref_root_pos"][sel, :2]
    ref_path = float(np.sum(np.linalg.norm(np.diff(tr["ref_root_pos"][sel, :2], axis=0), axis=1)))
    out["root_drift"] = {"yaw_rmse_rad": float(np.sqrt(np.mean(dyaw ** 2))), "yaw_final_rad": float(dyaw[-1]),
                         "xy_rmse_m": float(np.sqrt(np.mean(np.sum(dxy ** 2, axis=1)))),
                         "xy_final_m": float(np.linalg.norm(dxy[-1])), "ref_xy_path_m": ref_path}
    return out


def _save(case: CaseResult, run_dir: Path) -> None:
    np.savez_compressed(run_dir / f"{case.name.replace(':', '_')}_trace.npz", **case.traces)


def main(argv: list[str] | None = None) -> int:
    from ..contracts.robot_spec import load_robot_spec
    from ..eval.datasets import load_replay_refs
    from ..wbc_deploy.policies.twist import TwistPolicy, default_reference

    ap = argparse.ArgumentParser(prog="python -m g1_teleop.tools.twist_sim_check", description=__doc__.split("\n")[0])
    ap.add_argument("--cases", default="default_stand,replay")
    ap.add_argument("--segments", default="all")
    ap.add_argument("--replay-asset", default="replay_refs_raw")
    ap.add_argument("--vel-mode", default="raw", choices=("raw", "box5", "zero"))
    ap.add_argument("--history-init", default=None, choices=("zeros", "training"))
    ap.add_argument("--wrist-roll", default=None, choices=("reference", "zero"))
    ap.add_argument("--stand-s", type=float, default=30.0)
    ap.add_argument("--max-replay-s", type=float, default=0.0, help="0 = whole segment")
    ap.add_argument("--lookahead-s", type=float, default=0.0)
    ap.add_argument("--max-lag-s", type=float, default=0.3)
    ap.add_argument("--plant-variant", default="twist", choices=PLANT_VARIANTS,
                    help="'twist' = TWIST's plant unchanged; 'wrist_implicit_damping' = labelled diagnostic deviation")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-traces", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config("wbc_twist")
    spec = load_robot_spec(cfg.get("robot_config", "robot_g1_29dof"))
    xml, asset_info = prepare_sim_assets(cfg)
    plant = TwistPlant(xml, cfg, spec, variant=a.plant_variant)
    policy = TwistPolicy(history_init=a.history_init, wrist_roll_target=a.wrist_roll)
    # the plant gains must be TWIST's sim gains (fidelity of the adapter's kp / kd)
    if not (np.array_equal(policy.kp[plant.sdk_idx], plant.twist_kp) and
            np.array_equal(policy.kd[plant.sdk_idx], plant.twist_kd)):
        raise RuntimeError("adapter kp / kd differ from TWIST's sim stiffness / damping")
    run_name = a.run_name or time.strftime("%Y%m%d_%H%M%S") + f"_{a.vel_mode}"
    run_dir = output_dir("twist", "sim_check", run_name)
    q_init = initial_joints(cfg, spec)
    cases = [c.strip() for c in a.cases.split(",") if c.strip()]
    results: dict = {"twist_example_motion": {"skipped": True, "reason": SKIPPED_EXAMPLE_REASON}}
    import mujoco

    label = ("SIMULATION ONLY (MuJoCo sim2sim on TWIST's own MJCF and gains); not a real-robot result"
             if a.plant_variant == "twist" else
             "SIMULATION ONLY, DIAGNOSTIC PLANT VARIANT (wrist-roll damping integrated implicitly; deviates from "
             "TWIST's sim); not a real-robot result")
    meta = {"label": label, "plant_variant": a.plant_variant,
            "policy": policy.describe(), "plant": asset_info, "mujoco": mujoco.__version__,
            "sim_dt_s": plant.dt, "decimation": int(cfg["twist_sim"]["decimation"]), "vel_mode": a.vel_mode,
            "lookahead_s": a.lookahead_s, "replay_asset": a.replay_asset, "tilt_limit_deg": TILT_LIMIT_DEG,
            "legacy_min_pelvis_z_m": LEGACY_MIN_PELVIS_Z_M, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "conditions": "host shared with other jobs; policy ms and real-time factor are indicative"}
    if "default_stand" in cases:
        ref = default_reference()
        res = run_case("default_stand", policy, plant, lambda tau, seq: (ref, -1), a.stand_s, eval_start_s=0.0,
                       init_root_pos=cfg["twist_sim"]["initial_root_pos_m"], init_root_quat=ref.root_quat_wxyz,
                       init_q29=q_init, max_lag_s=a.max_lag_s)
        results["default_stand"] = res.summary
        if not a.no_traces:
            _save(res, run_dir)
        print(json.dumps({"default_stand": res.summary}, indent=1, default=str), flush=True)
    if "replay" in cases:
        refs = load_replay_refs(a.replay_asset)
        segs = list(refs) if a.segments == "all" else [s.strip() for s in a.segments.split(",")]
        for seg in segs:
            t, q36 = refs[seg]
            q36 = q36.copy()
            q36[:, 3:7] /= np.linalg.norm(q36[:, 3:7], axis=1, keepdims=True)
            if a.max_replay_s > 0.0:
                keep = t - t[0] <= a.max_replay_s
                t, q36 = t[keep], q36[keep]
            vel = causal_velocities(t, q36, a.vel_mode)
            yaw0 = yaw_from_quat_wxyz(q36[0, 3:7])
            dref = default_reference(root_xy=q36[0, 0:2], yaw_rad=yaw0)
            sched = ReplaySchedule(t=t, q36=q36, vel=vel, default_ref=dref, lookahead_s=a.lookahead_s)
            init_pos = [float(q36[0, 0]), float(q36[0, 1]), float(cfg["twist_sim"]["initial_root_pos_m"][2])]
            name = f"replay:{seg}"
            extra = {"segment": seg, "n_ref_samples": int(t.size), "ref_rate_hz": float(1.0 / np.median(np.diff(t))),
                     "ref_root_z_range_m": [float(q36[:, 2].min()), float(q36[:, 2].max())],
                     "ref_speed_p95_m_s": float(np.percentile(np.linalg.norm(vel[0], axis=1), 95)),
                     "ref_omega_p95_rad_s": float(np.percentile(np.linalg.norm(vel[1], axis=1), 95)),
                     "schedule": {"hold_s": sched.hold_s, "blend_s": sched.blend_s, "replay_from_s": sched.start_s}}
            res = run_case(name, policy, plant, sched, sched.duration_s, eval_start_s=sched.start_s,
                           init_root_pos=init_pos, init_root_quat=heading_quat_wxyz(q36[0, 3:7]), init_q29=q_init,
                           max_lag_s=a.max_lag_s, extra=extra)
            results[name] = res.summary
            if not a.no_traces:
                _save(res, run_dir)
            print(json.dumps({name: res.summary}, indent=1, default=str), flush=True)
    (run_dir / "summary.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2, default=str),
                                          encoding="utf-8")
    print(f"[twist-sim] summary: {run_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
