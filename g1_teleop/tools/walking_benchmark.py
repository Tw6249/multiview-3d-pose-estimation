"""Closed-loop MuJoCo walking benchmark for g1_teleop (GmrRetargeter -> PolicyReferencePath / G1Controller -> TWIST).

SIMULATION ONLY (MuJoCo TwistPlant, 1 ms PGS). Nothing reported by this tool is a real-robot or hardware result.

Input   Recorded Skeleton3D episodes from:
        - asset "live_frames_walk_20261113" (outputs/recordings/live_stream_frames_20261113_030912.jsonl: 4-camera
          indoor standing, walking and turning windows walk_w0..walk_w4, walk_edge, walk_cont_140s), and
        - optional vision log.npz runs under outputs/g1_teleop/vision/ (mamma_3a_gmr_v8, seq2_upright_v8,
          seq2_sports_v8 when present).
        Configurations: configs/retarget_gmr.json, configs/wbc_controller.json, configs/wbc_twist.json,
        configs/robot_g1_29dof.json, and optional outputs/g1_teleop/coverage/coverage.json (capture-zone reference).
Output  JSON report (default outputs/g1_teleop/walking_benchmark/summary.json) and compact console summary.
        Per episode:
          completed / survived_primary (no non-foot floor contact and pelvis tilt < 45 deg),
          track_share (fraction of evaluation policy ticks with LossFallback status == "tracking"),
          ref_net_m, phys_net_m, net_ratio, ref_path_m, phys_path_m, path_ratio (horizontal pelvis XY in W),
          knee_rom_rad (mean left/right p95 - p5 knee swing on physical G1),
          lag_ms (best cross-correlation lag in [0, 500] ms on 23 policy joints),
          tilt_p95_deg, tilt_max_deg, shake_p50_deg, shake_p95_deg (> 5 Hz RMS on non-wrist policy joints per 0.5 s),
          gait (--mode path only; eval/gait.py): physical foot lift-offs (no floor contact, simulator ground truth)
          matched one-to-one against the swings of the fed reference (kinematic ankle rise > 2 cm), shifted by lag_ms:
          ref_swings, liftoffs, short_liftoffs (< 0.14 s, "shuffle" steps), extra_liftoffs, missed_ref_swings,
          operator_xy_bounds_m (observed >=3-view human mid-hip XY min/max in W).
        In --mode controller, also reports phase transitions (stance_entered_s, alignment_passed_s, clutch_entered_s,
        track_entered_s), damping_reason (None if clean), and slew_clipped_steps.
Units   m, s, rad, rad/s; tilt and shake in deg; lag in ms.
Frames  World W (+X forward, +Y left, +Z up, floor z = 0); quaternions [w, x, y, z]; 29-joint Unitree SDK order.
Time    Simulated monotonic host seconds t_s (1000 Hz physics, 500 Hz command_tick, 50 Hz policy_tick). Vision capture
        timestamps t_capture_s are mapped causally without lookahead.
Failure AssetMissing exits with code 2 from CLI (or raises in library calls); AssetHashMismatch raises immediately;
        any MuJoCo fall (non-foot floor contact or tilt >= 45 deg) or G1Controller safety DAMPING latch is recorded
        verbatim without clamping or masking.
Verify  g1_teleop/tests/test_walking_closed_loop.py.

Usage:
  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.walking_benchmark [--mode path|controller]
      [--episodes walk_w0 walk_w2 walk_w4 ...] [--ref-ema-tau-s TAU] [--two-view-bridge] [--out PATH]
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np                                                                       # noqa: E402

from ..assets import OUTPUT_ROOT, AssetMissing, asset_entry, output_dir                  # noqa: E402
from ..config import load_config                                                         # noqa: E402
from ..contracts.conventions import (                                                    # noqa: E402
    heading_quat_wxyz, tilt_rad_from_quat_wxyz, yaw_from_quat_wxyz,
)
from ..contracts.keypoints import KP, TRUNK                                              # noqa: E402
from ..contracts.messages import VALID_TRACKING_STATUS, RobotReference, Skeleton3D       # noqa: E402
from ..contracts.robot_spec import RobotSpec, load_robot_spec                            # noqa: E402
from ..eval.datasets import iter_live_frame_log                                          # noqa: E402
from ..eval.gait import air_from_height, gait_fidelity                                   # noqa: E402
from ..eval.metrics import best_lag, windowed_hf_rms                                     # noqa: E402
from .twist_sim_check import (                                                           # noqa: E402
    PLANT_VARIANTS, TILT_LIMIT_DEG, TwistPlant, initial_joints, prepare_sim_assets, run_case,
)
from .vision_to_physics import ControllerPathSchedule, slew_filter                       # noqa: E402

WALK_JSONL_EPISODES: dict[str, tuple[int, int]] = {
    "walk_w0": (2, 584),
    "walk_w1": (2087, 2658),
    "walk_w2": (2622, 3200),
    "walk_w3": (3191, 3613),
    "walk_w4": (3960, 4300),
    "walk_edge": (26250, 26710),
    "walk_cont_140s": (2, 4300),
}

VISION_NPZ_EPISODES: dict[str, str] = {
    "mamma": "mamma_3a_gmr_v8",
    "seq2_up": "seq2_upright_v8",
    "seq2_sp": "seq2_sports_v8",
}

DEFAULT_PATH_EPISODES = ("walk_w0", "walk_w1", "walk_w2", "walk_w3", "walk_w4", "walk_edge", "walk_cont_140s",
                         "mamma", "seq2_up", "seq2_sp")
DEFAULT_CONTROLLER_EPISODES = ("walk_w2", "walk_w0", "walk_w4")


def load_episode_skeletons(name: str) -> list[Skeleton3D]:
    """Load Skeleton3D sequence for a named episode (manifest-verified JSONL or vision log.npz)."""
    if name in WALK_JSONL_EPISODES:
        start, stop = WALK_JSONL_EPISODES[name]
        return [fr.skeleton for fr in iter_live_frame_log("live_frames_walk_20261113", start=start, stop=stop)]
    if name in VISION_NPZ_EPISODES:
        npz_path = OUTPUT_ROOT / "vision" / VISION_NPZ_EPISODES[name] / "log.npz"
        if not npz_path.exists():
            raise AssetMissing(f"vision run log not present: {npz_path}")
        z = np.load(npz_path, allow_pickle=True)
        pts = np.asarray(z["points_m"], dtype=np.float64)
        valid = np.asarray(z["valid"], dtype=bool)
        nv = np.asarray(z["n_views"], dtype=np.int64)
        rp = np.asarray(z["reproj_px"], dtype=np.float64)
        ts = np.asarray(z["tracking_state"]).astype(str)
        tc = np.asarray(z["t_capture_s"], dtype=np.float64)
        seq = np.asarray(z["seq"], dtype=np.int64)
        return [Skeleton3D(seq=int(seq[k]), t_capture_s=float(tc[k]), points_m=pts[k], valid=valid[k],
                           n_views=nv[k], reproj_px=rp[k], tracking_state=str(ts[k]), filtered="one_euro",
                           backend="vision_npz") for k in range(tc.size)]
    known = sorted(list(WALK_JSONL_EPISODES) + list(VISION_NPZ_EPISODES))
    raise ValueError(f"unknown episode {name!r}; known: {known}")


def operator_xy_summary(skeletons: list[Skeleton3D], min_views: int = 3) -> dict:
    """Observed >=min_views human mid-hip XY bounds and path/net span in W (m)."""
    tr = [KP[n] for n in TRUNK]
    hips = [0.5 * (sk.points_m[KP["left_hip"], :2] + sk.points_m[KP["right_hip"], :2])
            for sk in skeletons
            if np.all(sk.valid[tr]) and np.all(np.isfinite(sk.points_m[tr])) and np.all(sk.n_views[tr] >= min_views)]
    if len(hips) < 2:
        return {"n_frames": len(hips), "xy_min_m": None, "xy_max_m": None, "human_net_m": 0.0, "human_path_m": 0.0}
    h = np.asarray(hips, dtype=np.float64)
    return {
        "n_frames": int(h.shape[0]),
        "xy_min_m": [round(float(v), 3) for v in np.min(h, axis=0)],
        "xy_max_m": [round(float(v), 3) for v in np.max(h, axis=0)],
        "human_net_m": round(float(np.linalg.norm(h[-1] - h[0])), 3),
        "human_path_m": round(float(np.sum(np.linalg.norm(np.diff(h, axis=0), axis=1))), 3),
    }


def retarget_episode(skeletons: list[Skeleton3D], gmr_cfg: dict | None = None, *, model=None,
                     spec: RobotSpec | None = None) -> dict:
    """Causal per-frame GmrRetargeter pass returning RobotReference list and packed stream arrays."""
    from ..retargeting.gmr_backend import GmrRetargeter

    rt = GmrRetargeter(gmr_cfg, spec=spec, model=model)
    rt.reset()
    refs: list[RobotReference] = []
    bridged_frames = 0
    for sk in skeletons:
        refs.append(rt.step(sk))
        if rt.last_diagnostics.two_view_bridged:
            bridged_frames += 1
    q36 = np.asarray([r.to_q36() for r in refs], dtype=np.float64)
    dq35 = np.asarray([r.to_dq35() for r in refs], dtype=np.float64)
    st = np.asarray([r.status for r in refs])
    t = np.asarray([float(r.t_capture_s) for r in refs], dtype=np.float64)
    valid = np.isin(st, VALID_TRACKING_STATUS) & np.all(np.isfinite(q36), axis=1) & np.all(np.isfinite(dq35), axis=1)
    return {"references": refs, "t": t, "q36": q36, "dq35": dq35, "valid": valid, "status": st,
            "scale": rt.scale, "two_view_bridged_frames": bridged_frames}


class FootProbe:
    """Wraps a run_case reference schedule and records, per policy tick, whether each foot (left, right) touches the
    floor in the plant. Simulator ground truth for metrics only: nothing here reaches the policy or the reference."""

    def __init__(self, plant: TwistPlant, schedule) -> None:
        self.plant, self.schedule = plant, schedule
        names = {b: (plant.model.body(b).name or "") for b in plant.foot_bodies}
        self.foot_ids = tuple(next(b for b, n in names.items() if n.startswith(side)) for side in ("left", "right"))
        self.contact: list[tuple[bool, bool]] = []

    def __call__(self, tau: float, seq: int):
        d, floor = self.plant.data, self.plant.floor_geom
        con = [False, False]
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if floor in (g1, g2):
                body = int(self.plant.model.geom_bodyid[g2 if g1 == floor else g1])
                for s, fb in enumerate(self.foot_ids):
                    if body == fb:
                        con[s] = True
        self.contact.append((con[0], con[1]))
        return self.schedule(tau, seq)

    def reference_ankle_height(self, ref_root_pos, ref_root_quat, ref_q29) -> np.ndarray:
        """(T, 2) kinematic ankle-roll body height (m) of the fed reference (root pose + 29 SDK joints) on the
        plant's own model."""
        import mujoco
        d2 = mujoco.MjData(self.plant.model)
        out = np.zeros((len(ref_q29), 2))
        for k in range(len(ref_q29)):
            d2.qpos[0:3] = ref_root_pos[k]
            d2.qpos[3:7] = ref_root_quat[k]
            d2.qpos[self.plant.qadr] = np.asarray(ref_q29[k])[self.plant.sdk_idx]
            mujoco.mj_kinematics(self.plant.model, d2)
            out[k] = [d2.xpos[b][2] for b in self.foot_ids]
        return out


def evaluate_path_episode(stream: dict, *, ctrl_cfg: dict, twist_cfg: dict, spec: RobotSpec, xml: Path,
                          policy, plant_variant: str = "twist", default_ref_fn=None) -> dict:
    """50 Hz ControllerPathSchedule + TargetSlewLimiter + WholeBodyPolicy + TwistPlant closed-loop evaluation."""
    from ..wbc_deploy.policies.sonic import default_reference as sonic_default_ref
    from ..wbc_deploy.policies.twist import default_reference as twist_default_ref
    from ..wbc_deploy.policies.twist2 import default_reference as twist2_default_ref
    from ..wbc_deploy.policies.yahmp import default_reference as yahmp_default_ref
    from .twist_sim_check import _sim_cfg

    if default_ref_fn is not None:
        dref_fn = default_ref_fn
    elif getattr(policy, "name", "").startswith("yahmp"):
        dref_fn = yahmp_default_ref
    elif getattr(policy, "name", "").startswith("sonic"):
        dref_fn = sonic_default_ref
    else:
        dref_fn = twist2_default_ref if "sim" in twist_cfg else twist_default_ref
    valid = stream["valid"]
    if not valid.any():
        return {"completed": False, "survived_primary": False, "error": "no_tracked_frames"}
    k0 = int(np.flatnonzero(valid)[0])
    sub = {k: v[k0:] for k, v in stream.items() if isinstance(v, np.ndarray)}
    q0 = sub["q36"][0]
    dref = dref_fn(root_xy=q0[0:2], yaw_rad=yaw_from_quat_wxyz(q0[3:7]))
    sched = ControllerPathSchedule(sub, dref, ctrl_cfg, hold_s=1.0, blend_s=1.0)
    plant = TwistPlant(xml, twist_cfg, spec, variant=plant_variant)
    policy.reset()
    init_pos = [float(q0[0]), float(q0[1]), float(_sim_cfg(twist_cfg)["initial_root_pos_m"][2])]
    probe = FootProbe(plant, sched)
    res = run_case("walking_benchmark:path", policy, plant, probe, sched.duration_s, eval_start_s=sched.start_s,
                   init_root_pos=init_pos, init_root_quat=heading_quat_wxyz(q0[3:7]),
                   init_q29=initial_joints(twist_cfg, spec), target_filter=slew_filter(ctrl_cfg))
    tr = res.traces
    m_ev = tr["t"] >= sched.start_s
    root_phys = tr["pelvis_pos"][m_ev]
    root_ref = tr["ref_root_pos"][m_ev]
    phys_path = float(np.sum(np.linalg.norm(np.diff(root_phys[:, :2], axis=0), axis=1))) if root_phys.shape[0] > 1 else 0.0
    phys_net = float(np.linalg.norm(root_phys[-1, :2] - root_phys[0, :2])) if root_phys.shape[0] > 1 else 0.0
    ref_path = float(np.sum(np.linalg.norm(np.diff(root_ref[:, :2], axis=0), axis=1))) if root_ref.shape[0] > 1 else 0.0
    ref_net = float(np.linalg.norm(root_ref[-1, :2] - root_ref[0, :2])) if root_ref.shape[0] > 1 else 0.0

    names = [spec.joint_names[i] for i in policy.policy_sdk_idx]
    body = [k for k, n in enumerate(names) if "wrist" not in n]
    hf = windowed_hf_rms(tr["q23"][m_ev][:, body], 50.0, 0.5, 5.0) if m_ev.sum() >= 25 else np.zeros(0)
    fb = np.asarray(sched.fallback_status)
    if fb.size == tr["t"].size:
        fb = fb[m_ev]
    lk_i, rk_i = names.index("left_knee_joint"), names.index("right_knee_joint")
    if m_ev.sum() >= 5:
        knee_rom = float(0.5 * ((np.percentile(tr["q23"][m_ev, lk_i], 95) - np.percentile(tr["q23"][m_ev, lk_i], 5)) +
                                (np.percentile(tr["q23"][m_ev, rk_i], 95) - np.percentile(tr["q23"][m_ev, rk_i], 5))))
    else:
        knee_rom = 0.0
    tilt = res.summary.get("tilt_deg")
    rmse = res.summary.get("joint_rmse_rad")
    gait = None
    if len(policy.policy_sdk_idx) == tr["ref_q23"].shape[1] == 29 and m_ev.sum() >= 50:   # needs the full 29-joint reference
        fall_s = res.summary.get("primary_fall_s")
        m_gait = m_ev if fall_s is None else m_ev & (tr["t"] < fall_s - 0.2)
        ref_q29 = np.zeros((tr["t"].size, 29))
        ref_q29[:, policy.policy_sdk_idx] = tr["ref_q23"]
        ref_z = probe.reference_ankle_height(tr["ref_root_pos"], tr["ref_root_quat"], ref_q29)
        ref_air = np.stack([air_from_height(ref_z[:, s], m_gait) for s in range(2)], axis=1)
        phys_air = ~np.asarray(probe.contact, dtype=bool)[:tr["t"].size]
        gait = gait_fidelity(ref_air, phys_air, float(policy.control_dt_s), eval_mask=m_gait,
                             lag_s=float(rmse["best_lag_s"]) if rmse is not None else 0.0)
    t_all = tr["tilt_deg"]
    survived = bool(res.summary["survived"])
    return {
        "mode": "path",
        "completed": survived,
        "survived_primary": survived,
        "fall_s": res.summary.get("primary_fall_s"),
        "fall_reason": res.summary.get("primary_reason"),
        "track_share": round(float(np.mean(fb == "tracking")) if fb.size else 0.0, 3),
        "ref_net_m": round(ref_net, 3),
        "phys_net_m": round(phys_net, 3),
        "net_ratio": round(phys_net / max(ref_net, 1e-6), 3) if ref_net > 1e-3 else 0.0,
        "ref_path_m": round(ref_path, 3),
        "phys_path_m": round(phys_path, 3),
        "path_ratio": round(phys_path / max(ref_path, 1e-6), 3) if ref_path > 1e-3 else 0.0,
        "knee_rom_rad": round(knee_rom, 3),
        "lag_ms": round(1e3 * float(rmse["best_lag_s"]), 1) if rmse is not None else math.nan,
        "rmse_rad": round(float(rmse["at_best_lag"]), 3) if rmse is not None else math.nan,
        "tilt_p95_deg": (round(float(tilt["p95"]), 2) if tilt is not None
                         else (round(float(np.percentile(t_all, 95)), 2) if t_all.size else math.nan)),
        "tilt_max_deg": (round(float(tilt["max"]), 2) if tilt is not None
                         else (round(float(np.max(t_all)), 2) if t_all.size else math.nan)),
        "shake_p50_deg": round(float(np.degrees(np.median(hf))), 3) if hf.size else math.nan,
        "shake_p95_deg": round(float(np.degrees(np.percentile(hf, 95))), 3) if hf.size else math.nan,
        "gait": gait,
    }


def evaluate_controller_episode(stream: dict, *, ctrl_cfg: dict, twist_cfg: dict, spec: RobotSpec, xml: Path,
                                policy, plant_variant: str = "wrist_implicit_damping", stand_prefix_s: float = 0.0,
                                ramp_mode: str = "handoff", ref_path_scale: float = 1.0,
                                traces_out: dict | None = None, smpl_stance=None,
                                engage_after_s: float = 0.0) -> dict:
    """Full end-to-end G1Controller(stage='ground') + TwistPolicy + TwistPlant simulation at 500 Hz / 50 Hz / 1000 Hz.

    stream["references"] may hold RobotReference (retarget_episode) or, for a policy with encoder_mode 'smpl',
    SmplReference (smpl_sonic_benchmark.retarget_episode_smpl; NEW 2026-11-20): the controller then runs its SMPL
    reference kind. ref_path_scale multiplies the reference root path / net displacement (SMPL root positions are at
    human scale; GMR's are already robot-scaled: 1.0). With SMPL references lag_ms is measured on the knees (SMPL knee
    angle vs G1 knee joint, as smpl_sonic_benchmark) and rmse_rad is NaN (no joint-angle reference). traces_out
    (optional dict, diagnostics only) receives the per-policy-tick arrays the metrics come from; it does not change
    the run.
    engage_after_s (NEW 2026-11-20, default 0 = as before): engage is not requested before this simulated time, so
    the robot first stands in STANCE under the policy. With the 0.2 s 'handoff' ramp and an immediate engage the
    policy's take-over transient (several joints move 5-7 deg per 20 ms tick during the first ticks; also with a
    perfectly still reference: 0.60 deg in the first 0.5 s shake window) falls into the CLUTCH / TRACK evaluation;
    on the robot the operator engages long after the policy has settled.

    WAIT_STATE -> RAMP -> STANCE -> PoseAlignmentGate (1.0 s hold on live retargeted reference vs MuJoCo state.q) ->
    request_engage() -> CLUTCH (2.0 s cosine) -> TRACK.
    ramp_mode:
      'handoff' (default for unsupported ground simulation): keeps startup.check_ramp_self_collision = True and all
        safety / alignment / clutch parameters unchanged, while setting ramp_to_stance_s = 0.2, gain_ramp_s = 0.0,
        arm_adducted_threshold_rad = 0.0 because in MuJoCo there is no gantry rope supporting the pelvis during a
        3.0 s open-loop zero-gain RAMP.
      'open_loop_3s': runs the raw 3.0 s open-loop RAMP on unsupported ground (documents open-loop collapse without a
        gantry).
    plant_variant: defaults to 'wrist_implicit_damping' (labelled diagnostic plant from twist_sim_check.py) because
      TWIST's MJCF omits wrist_roll armature, causing >20 rad/s numerical chatter at dt=1 ms that trips G1Controller's
      max_joint_speed_rad_s monitor under variant='twist'.
    """
    from ..wbc_deploy.controller import G1Controller

    if ramp_mode not in ("handoff", "open_loop_3s"):
        raise ValueError(f"ramp_mode must be 'handoff' or 'open_loop_3s', got {ramp_mode!r}")
    eff_ctrl_cfg = copy.deepcopy(ctrl_cfg)
    if ramp_mode == "handoff":
        eff_ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.2
        eff_ctrl_cfg["startup"]["gain_ramp_s"] = 0.0
        eff_ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = 0.0

    refs_raw: list[RobotReference] = stream["references"]
    t_cap = stream["t"]
    if not stream["valid"].any():
        return {"mode": "controller", "completed": False, "survived_primary": False, "error": "no_tracked_frames"}
    k0 = int(np.flatnonzero(stream["valid"])[0])
    from ..contracts.smpl import SmplReference, smpl_reference_to_vector as _smpl_vec
    smpl_mode = isinstance(refs_raw[k0], SmplReference)
    q0 = np.r_[refs_raw[k0].root_pos_m, refs_raw[k0].root_quat_wxyz] if smpl_mode else stream["q36"][k0]

    from .twist_sim_check import _sim_cfg

    plant = TwistPlant(xml, twist_cfg, spec, variant=plant_variant)
    init_pos = [0.0, 0.0, float(_sim_cfg(twist_cfg)["initial_root_pos_m"][2])]
    plant.reset(init_pos, heading_quat_wxyz(q0[3:7]), spec.default_stance.copy())
    policy.reset()
    controller = G1Controller(policy, stage="ground", control="policy", cfg=eff_ctrl_cfg, spec=spec, t_start_s=0.0,
                              smpl_stance=smpl_stance)

    cmd_dt = 1.0 / float(ctrl_cfg["rates"]["command_hz"])            # 0.002 s (500 Hz)
    pol_every = int(round(float(ctrl_cfg["rates"]["command_hz"]) / float(ctrl_cfg["rates"]["policy_hz"])))  # 10 (50 Hz)
    substeps = int(round(cmd_dt / plant.dt))                         # 2 substeps of 1 ms
    t0_cap = float(t_cap[0])
    stream_dur_s = float(t_cap[-1] - t0_cap) + float(stand_prefix_s)
    n_cmd_steps = int(math.ceil(stream_dur_s / cmd_dt))

    engaged_requested = False
    phase_times: dict[str, float | None] = {
        "stance_entered_s": None, "alignment_passed_s": None, "clutch_entered_s": None, "track_entered_s": None,
    }
    fall_s: float | None = None
    fall_contact: str | None = None

    pol_t: list[float] = []
    pol_phase: list[str] = []
    pol_fb: list[str] = []
    pelvis_xyz: list[np.ndarray] = []
    ref_xyz: list[np.ndarray] = []
    tilts_deg: list[float] = []
    q23_phys: list[np.ndarray] = []
    q23_ref: list[np.ndarray] = []
    q29_phys: list[np.ndarray] = []
    pelvis_quat_tick: list[np.ndarray] = []              # physical pelvis orientation per policy tick (traces only)
    ref_body_tick: list[np.ndarray] = []                 # conditioned reference body per policy tick (traces only)
    smpl_knee_ref: list[np.ndarray] = []
    ref_valid_tick: list[bool] = []

    def bus_reference_at(t_s: float):
        if stand_prefix_s > 0.0 and (t_cap[k0] - t0_cap) <= t_s < (t_cap[k0] - t0_cap) + stand_prefix_s:
            idx = k0
            t_pub = t_s
        else:
            eff = t_s - (stand_prefix_s if t_s >= (t_cap[k0] - t0_cap) + stand_prefix_s else 0.0)
            idx = int(np.searchsorted(t_cap, t0_cap + eff + 1e-9, side="right") - 1)
            idx = min(max(idx, 0), len(refs_raw) - 1)
            if stand_prefix_s > 0.0 and idx >= k0:
                t_pub = float(t_cap[idx] - t0_cap) + stand_prefix_s
            else:
                t_pub = float(t_cap[idx] - t0_cap)
        r = refs_raw[idx]
        if smpl_mode:
            return SmplReference(seq=int(r.seq), t_capture_s=float(r.t_capture_s),
                                 t_host_publish_s=min(float(t_s), float(t_pub)), root_pos_m=r.root_pos_m.copy(),
                                 root_quat_wxyz=r.root_quat_wxyz.copy(), joints_local_m=r.joints_local_m.copy(),
                                 wrist_q6_rad=r.wrist_q6_rad.copy(), status=r.status, source=r.source)
        return RobotReference(
            seq=int(r.seq), t_capture_s=float(r.t_capture_s), t_host_publish_s=min(float(t_s), float(t_pub)),
            root_pos_m=r.root_pos_m.copy(), root_quat_wxyz=r.root_quat_wxyz.copy(),
            joint_pos_rad=r.joint_pos_rad.copy(), root_lin_vel_m_s=r.root_lin_vel_m_s.copy(),
            root_ang_vel_rad_s=r.root_ang_vel_rad_s.copy(), joint_vel_rad_s=r.joint_vel_rad_s.copy(),
            status=r.status, source=r.source,
        )

    for step_idx in range(n_cmd_steps):
        t_s = (step_idx + 1) * cmd_dt
        state = plant.read_state(t_s)
        if step_idx % pol_every == 0:
            bus_ref = bus_reference_at(t_s)
            pdiag = controller.policy_tick(state, bus_ref, t_s)
            if (controller.phase == "STANCE" and controller.alignment_status.passed and not engaged_requested
                    and t_s >= engage_after_s):
                if phase_times["alignment_passed_s"] is None:
                    phase_times["alignment_passed_s"] = round(t_s, 3)
                controller.request_engage()
                engaged_requested = True
                # Re-evaluate engage immediately on the next policy tick (standard 20 ms latency)
            p_pos, p_quat = plant.pelvis_pose()
            tilt_d = math.degrees(tilt_rad_from_quat_wxyz(p_quat))
            cref = pdiag.get("reference")
            pol_t.append(t_s)
            pol_phase.append(controller.phase)
            pol_fb.append(str(pdiag.get("fallback", "")))
            pelvis_xyz.append(p_pos)
            pelvis_quat_tick.append(np.asarray(p_quat, dtype=np.float64).copy())
            ref_xyz.append(cref.root_pos_m.copy() if cref is not None else np.zeros(3))
            tilts_deg.append(tilt_d)
            q23_phys.append(state.q[policy.policy_sdk_idx].copy())
            q29_phys.append(np.asarray(state.q, dtype=np.float64).copy())
            ref_body_tick.append(np.asarray(controller.ref_stance_body if cref is None else
                                            (_smpl_vec(cref)[7:] if smpl_mode else cref.joint_pos_rad),
                                            dtype=np.float64).copy())
            ref_valid_tick.append(bool(pdiag.get("ref_valid", False)))
            if smpl_mode:
                from .smpl_sonic_benchmark import smpl_knee_angles_rad
                smpl_knee_ref.append(smpl_knee_angles_rad(cref.joints_local_m) if cref is not None
                                     else np.zeros(2))
            else:
                q23_ref.append(cref.joint_pos_rad[policy.policy_sdk_idx].copy() if cref is not None
                               else spec.default_stance[policy.policy_sdk_idx].copy())

        cmd = controller.command_tick(state, t_s)
        ph = controller.phase
        if ph == "STANCE" and phase_times["stance_entered_s"] is None:
            phase_times["stance_entered_s"] = round(t_s, 3)
        elif ph == "CLUTCH" and phase_times["clutch_entered_s"] is None:
            phase_times["clutch_entered_s"] = round(t_s, 3)
        elif ph == "TRACK" and phase_times["track_entered_s"] is None:
            phase_times["track_entered_s"] = round(t_s, 3)

        if cmd is not None:
            plant.step_pd(cmd.q, cmd.kp, cmd.kd, substeps)
        p_pos, p_quat = plant.pelvis_pose()
        contact = plant.non_foot_floor_contact()
        tilt_d = math.degrees(tilt_rad_from_quat_wxyz(p_quat))
        if fall_s is None and (contact is not None or tilt_d >= TILT_LIMIT_DEG):
            fall_s = round(t_s, 3)
            fall_contact = contact
        if fall_s is not None and t_s - fall_s >= 0.5:
            break

    phases_arr = np.asarray(pol_phase)
    m_trk = phases_arr == "TRACK"
    m_eval = np.isin(phases_arr, ("CLUTCH", "TRACK"))
    p_arr = np.asarray(pelvis_xyz)
    r_arr = np.asarray(ref_xyz)
    q_phys = np.asarray(q23_phys)
    q_ref = np.asarray(q23_ref)
    t_arr = np.asarray(tilts_deg)

    if m_eval.sum() >= 2:
        phys_path = float(np.sum(np.linalg.norm(np.diff(p_arr[m_eval, :2], axis=0), axis=1)))
        phys_net = float(np.linalg.norm(p_arr[m_eval][-1, :2] - p_arr[m_eval][0, :2]))
        ref_path = ref_path_scale * float(np.sum(np.linalg.norm(np.diff(r_arr[m_eval, :2], axis=0), axis=1)))
        ref_net = ref_path_scale * float(np.linalg.norm(r_arr[m_eval][-1, :2] - r_arr[m_eval][0, :2]))
    else:
        phys_path = phys_net = ref_path = ref_net = 0.0

    names = [spec.joint_names[i] for i in policy.policy_sdk_idx]
    body = [k for k, n in enumerate(names) if "wrist" not in n]
    hf = windowed_hf_rms(q_phys[m_eval][:, body], 50.0, 0.5, 5.0) if m_eval.sum() >= 25 else np.zeros(0)
    lk_i, rk_i = names.index("left_knee_joint"), names.index("right_knee_joint")
    if m_eval.sum() >= 5:
        knee_rom = float(0.5 * ((np.percentile(q_phys[m_eval, lk_i], 95) - np.percentile(q_phys[m_eval, lk_i], 5)) +
                                (np.percentile(q_phys[m_eval, rk_i], 95) - np.percentile(q_phys[m_eval, rk_i], 5))))
        lag_max = max(0.5, float(getattr(policy, "preview_s", 0.0) or 0.0) + 0.5)
        if smpl_mode:
            rk = np.asarray(smpl_knee_ref)[m_eval]
            qk = q_phys[m_eval][:, [lk_i, rk_i]]
            lag_s, _ = best_lag(rk - rk.mean(axis=0), qk - qk.mean(axis=0), 50.0, max_lag_s=lag_max)
            rmse_rad = math.nan
        else:
            lag_s, rmse_best = best_lag(q_ref[m_eval], q_phys[m_eval], 50.0, max_lag_s=lag_max)
            rmse_rad = round(float(rmse_best), 3)
        lag_ms = round(1e3 * float(lag_s), 1)
    else:
        knee_rom, lag_ms, rmse_rad = 0.0, math.nan, math.nan

    fb_arr = np.asarray(pol_fb)
    survived_primary = fall_s is None
    clean_controller = controller.damping_reason is None and phase_times["track_entered_s"] is not None
    if traces_out is not None:
        traces_out.update(t=np.asarray(pol_t), phase=phases_arr, fallback=fb_arr, pelvis_pos=p_arr, ref_root_pos=r_arr,
                          pelvis_quat=np.asarray(pelvis_quat_tick),
                          tilt_deg=t_arr, q29=np.asarray(q29_phys), ref_body=np.asarray(ref_body_tick),
                          ref_valid=np.asarray(ref_valid_tick, dtype=bool),
                          t0_capture_s=t0_cap, controller_stats=controller.stats(), events=controller.events)
    return {
        "mode": "controller",
        "reference_kind": controller.reference_kind,
        "plant_variant": plant_variant,
        "ramp_mode": ramp_mode,
        "completed": bool(survived_primary and clean_controller),
        "survived_primary": survived_primary,
        "fall_s": fall_s,
        "fall_contact": fall_contact,
        "final_phase": controller.phase,
        "damping_reason": controller.damping_reason,
        "alignment_last_summary": controller.alignment_status.summary(),
        "phase_times_s": phase_times,
        "slew_clipped_steps": int(controller.slew_clipped_steps),
        "track_ticks": int(m_trk.sum()),
        "track_share": round(float(np.mean(fb_arr[m_eval] == "tracking")) if m_eval.any() else 0.0, 3),
        "ref_net_m": round(ref_net, 3),
        "phys_net_m": round(phys_net, 3),
        "net_ratio": round(phys_net / max(ref_net, 1e-6), 3) if ref_net > 1e-3 else None,
        "ref_path_m": round(ref_path, 3),
        "phys_path_m": round(phys_path, 3),
        "path_ratio": round(phys_path / max(ref_path, 1e-6), 3) if ref_path > 1e-3 else None,
        "knee_rom_rad": round(knee_rom, 3),
        "lag_ms": lag_ms,
        "rmse_rad": rmse_rad,
        "tilt_p95_deg": round(float(np.percentile(t_arr, 95)), 2) if t_arr.size else math.nan,
        "tilt_max_deg": round(float(np.max(t_arr)), 2) if t_arr.size else math.nan,
        "shake_p50_deg": round(float(np.degrees(np.median(hf))), 3) if hf.size else math.nan,
        "shake_p95_deg": round(float(np.degrees(np.percentile(hf, 95))), 3) if hf.size else math.nan,
    }


def run_benchmark(*, modes: tuple[str, ...] = ("path", "controller"),
                  path_episodes: tuple[str, ...] = DEFAULT_PATH_EPISODES,
                  controller_episodes: tuple[str, ...] = DEFAULT_CONTROLLER_EPISODES,
                  policy_name: str = "twist2",
                  preview_s: float | None = None,
                  ref_ema_tau_s: float | None = None,
                  two_view_bridge: bool = False,
                  plant_variant: str | None = None,
                  controller_plant_variant: str | None = None,
                  controller_ramp_mode: str = "handoff",
                  skip_missing_optional: bool = True) -> dict:
    """Run requested benchmark modes and return a JSON-serializable report dict."""
    from ..retargeting.gmr_backend import load_effective_config
    from ..retargeting.robot_model import load_kinematic_model
    from ..wbc_deploy.policies import load_policy
    from ..wbc_deploy.policy_binding import (bind_policy_controller_config, policy_sim_plant_variant,
                                             validate_sim_plant_for_policy)

    spec = load_robot_spec()
    gmr_cfg = copy.deepcopy(load_config("retarget_gmr"))
    if two_view_bridge:
        gmr_cfg.setdefault("two_view_bridge", {})["enabled"] = True
    eff_gmr = load_effective_config(gmr_cfg)
    kin_model = load_kinematic_model(eff_gmr["shared"]["robot"], spec)

    policy, twist_cfg, dref_fn = load_policy(policy_name, sim=True, preview_s=preview_s)
    default_plant = policy_sim_plant_variant(policy)
    plant_variant = default_plant if plant_variant is None else validate_sim_plant_for_policy(policy, plant_variant)
    controller_plant_variant = (
        default_plant
        if controller_plant_variant is None
        else validate_sim_plant_for_policy(policy, controller_plant_variant)
    )

    ctrl_cfg = bind_policy_controller_config(load_config("wbc_controller"), policy, spec=spec)
    if ref_ema_tau_s is not None:
        pc = ctrl_cfg["reference_conditioning"].setdefault("per_control", {}).setdefault("policy", {})
        pc["mode"] = "ema" if ref_ema_tau_s > 0.0 else "off"
        pc["q_ema_tau_s"] = float(ref_ema_tau_s)

    xml, sim_assets_meta = prepare_sim_assets(twist_cfg)

    cov_path = OUTPUT_ROOT / "coverage" / "coverage.json"
    coverage_info = None
    if cov_path.exists():
        cov = json.loads(cov_path.read_text(encoding="utf-8"))
        coverage_info = {
            "calibration": cov.get("calibration"),
            "area_m2_full_body_ge": cov.get("area_m2_full_body_ge"),
        }

    needed: list[str] = []
    if "path" in modes:
        needed.extend(path_episodes)
    if "controller" in modes:
        for ep in controller_episodes:
            if ep not in needed:
                needed.append(ep)

    retargeted: dict[str, dict] = {}
    xy_info: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for ep in needed:
        try:
            sks = load_episode_skeletons(ep)
        except AssetMissing as exc:
            if skip_missing_optional and ep in VISION_NPZ_EPISODES:
                skipped[ep] = str(exc)
                continue
            raise
        xy_info[ep] = operator_xy_summary(sks)
        retargeted[ep] = retarget_episode(sks, gmr_cfg, model=kin_model, spec=spec)

    results: dict[str, dict] = {}
    if "path" in modes:
        results["path"] = {}
        for ep in path_episodes:
            if ep not in retargeted:
                continue
            r = evaluate_path_episode(retargeted[ep], ctrl_cfg=ctrl_cfg, twist_cfg=twist_cfg, spec=spec, xml=xml,
                                      policy=policy, plant_variant=plant_variant, default_ref_fn=dref_fn)
            r["operator_xy"] = xy_info[ep]
            r["two_view_bridged_frames"] = retargeted[ep]["two_view_bridged_frames"]
            results["path"][ep] = r

    if "controller" in modes:
        results["controller"] = {}
        for ep in controller_episodes:
            if ep not in retargeted:
                continue
            # walk_w4 already starts with ~7.5 s of real standing before walking (stand_prefix_s = 0.0);
            # episodes that walk immediately after calibration hold frame k0 for 1.5 s so 1 s alignment finishes.
            prefix_s = 0.0 if ep == "walk_w4" else (1.5 if controller_ramp_mode == "handoff" else 4.5)
            r = evaluate_controller_episode(
                retargeted[ep], ctrl_cfg=ctrl_cfg, twist_cfg=twist_cfg, spec=spec, xml=xml, policy=policy,
                plant_variant=controller_plant_variant, stand_prefix_s=prefix_s, ramp_mode=controller_ramp_mode,
            )
            r["stand_prefix_s"] = prefix_s
            r["operator_xy"] = xy_info[ep]
            results["controller"][ep] = r

    pol_rc = {**ctrl_cfg["reference_conditioning"],
              **ctrl_cfg["reference_conditioning"].get("per_control", {}).get("policy", {})}
    return {
        "tool": "g1_teleop.tools.walking_benchmark",
        "label": "SIMULATION ONLY (MuJoCo TwistPlant, 1 ms PGS); not a dynamics-calibrated or real-robot result",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "policy": policy_name,
        "plant_variant": plant_variant,
        "controller_plant_variant": controller_plant_variant,
        "sim_assets_mjcf": sim_assets_meta["mjcf"],
        "walk_log_sha256": asset_entry("live_frames_walk_20261113").get("sha256"),
        "coverage": coverage_info,
        "config_summary": {
            "leg_reach_scale": eff_gmr["leg_reach_scale"],
            "knee_min_rad": eff_gmr["knee_min_rad"],
            "foot_orientation_hold": {k: v for k, v in eff_gmr["foot_orientation_hold"].items() if k != "note"},
            "two_view_bridge_enabled": bool(eff_gmr["two_view_bridge"]["enabled"]),
            "ref_conditioning_mode": pol_rc.get("mode"),
            "ref_delay_s": pol_rc.get("delay_s"),
            "q_ema_tau_s": pol_rc.get("q_ema_tau_s"),
            "joint_vel_scale": pol_rc.get("joint_vel_scale", 1.0),
            "max_tracking_error_rad": ctrl_cfg["safety"]["max_tracking_error_rad"],
            "max_target_rate_rad_s": ctrl_cfg["safety"]["max_target_rate_rad_s"],
            "policy_binding": ctrl_cfg.get("policy_binding"),
            "stance_height_m": ctrl_cfg["stance"]["height_m"],
        },
        "skipped_optional": skipped,
        "results": results,
    }


def _print_summary(report: dict) -> None:
    print(f"== {report['tool']} ({report['label']}) ==")
    cs = report["config_summary"]
    print(f"   leg_reach_scale={cs['leg_reach_scale']} knee_min_rad={cs['knee_min_rad']} "
          f"ref={cs.get('ref_conditioning_mode')}(delay={cs.get('ref_delay_s')},tau={cs['q_ema_tau_s']}) "
          f"two_view_bridge={cs['two_view_bridge_enabled']} plant={report['plant_variant']}")
    for mode, eps in report["results"].items():
        print(f"-- mode: {mode}")
        for ep, r in eps.items():
            extra = ""
            if mode == "controller":
                pt = r["phase_times_s"]
                extra = (f" phase={r['final_phase']} damp={r['damping_reason']} "
                         f"align@{pt['alignment_passed_s']}s track@{pt['track_entered_s']}s")
            print(f"   {ep:14s}: ok={str(r['completed']):5s} trk={r.get('track_share', 0):.2f} "
                  f"net={r['phys_net_m']:.2f}/{r['ref_net_m']:.2f}m "
                  f"path={r['phys_path_m']:.2f}/{r['ref_path_m']:.2f}m "
                  f"kROM={r['knee_rom_rad']:.2f} lag={r['lag_ms']:5.1f}ms "
                  f"tilt95={r['tilt_p95_deg']:4.1f} shake95={r['shake_p95_deg']:.3f}{extra}")
            g = r.get("gait")
            if g:
                print(f"   {'':14s}  gait: lift-offs {g['liftoffs']} (reference swings {g['ref_swings']}), "
                      f"short {g['short_liftoffs']}, extra {g['extra_liftoffs']}, missed {g['missed_ref_swings']}, "
                      f"short/min {g['short_liftoffs_per_min']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("path", "controller", "both"), default="both")
    ap.add_argument("--policy", choices=("twist2", "twist", "yahmp", "sonic", "sonic_lowlat"), default="twist2")
    ap.add_argument("--preview-s", type=float, default=None, help="override causal preview buffer delay (s, SONIC)")
    ap.add_argument("--episodes", nargs="+", default=None, help="override episode list for the selected mode(s)")
    ap.add_argument("--ref-ema-tau-s", type=float, default=None, help="override policy q_ema_tau_s (s)")
    ap.add_argument("--two-view-bridge", action="store_true", help="enable consistency-gated 2-view bridge")
    ap.add_argument("--plant-variant", choices=PLANT_VARIANTS, default=None,
                    help="TwistPlant variant for --mode path (default: policy controller_adaptation.sim.plant_variant)")
    ap.add_argument("--controller-plant-variant", choices=PLANT_VARIANTS, default=None,
                    help="TwistPlant variant for --mode controller (default: policy controller_adaptation.sim.plant_variant)")
    ap.add_argument("--controller-ramp", choices=("handoff", "open_loop_3s"), default="handoff",
                    help="controller startup mode on unsupported ground (default: handoff)")
    ap.add_argument("--out", default=None, help="JSON output path (default outputs/g1_teleop/walking_benchmark/summary.json)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    modes = ("path", "controller") if args.mode == "both" else (args.mode,)
    path_eps = tuple(args.episodes) if args.episodes else DEFAULT_PATH_EPISODES
    ctrl_eps = tuple(args.episodes) if args.episodes else DEFAULT_CONTROLLER_EPISODES
    try:
        report = run_benchmark(
            modes=modes,
            path_episodes=path_eps,
            controller_episodes=ctrl_eps,
            policy_name=args.policy,
            preview_s=args.preview_s,
            ref_ema_tau_s=args.ref_ema_tau_s,
            two_view_bridge=args.two_view_bridge,
            plant_variant=args.plant_variant,
            controller_plant_variant=args.controller_plant_variant,
            controller_ramp_mode=args.controller_ramp,
        )
    except AssetMissing as exc:
        print(f"asset missing: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else output_dir("walking_benchmark") / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.quiet:
        _print_summary(report)
        print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
