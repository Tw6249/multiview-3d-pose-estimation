"""End-to-end MuJoCo closed-loop evaluation for Leju Roban S17 (21 DoF + HEFT). SIMULATION ONLY.

Usage:
  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.roban_closed_loop \
      [--cases stand,walk_csv,live_replay] [--asset live_frames_dqzero] [--start 7881] [--seconds 15] [--run-name N]

Cases:
  stand:        6 s neutral standing through HeftPolicy -> 500 Hz RobanPhysicsPlant.
  walk_csv:     Official LejuLab 50 Hz HEFT walking clip (asset heft_roban_s17_walk_csv) through
                HeftPolicy (causal preview_s = 0.16 s) -> 500 Hz RobanPhysicsPlant.
  live_replay:  Recorded 4-camera human 3D skeleton stream (asset live_frames_dqzero) ->
                KeypointIKRetargeter("retarget_keypoint_ik_roban_s17") ->
                G1Controller(HeftPolicy, cfg=wbc_controller_roban_s17, stage="ground") ->
                500 Hz RobanPhysicsPlant (full state machine, alignment gate, safety monitors).

Outputs:
  outputs/g1_teleop/roban_closed_loop/<run-name>/summary.json
Scope:
  SIMULATION ONLY. Not a physical Roban validation.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from ..assets import asset_path, output_dir
from ..config import load_config
from ..contracts.conventions import tilt_rad_from_quat_wxyz
from ..contracts.messages import RobotReference
from ..contracts.robot_spec import load_robot_spec
from ..eval.metrics import latency_summary
from ..retargeting.heft_csv import load_heft_deploy_references
from ..wbc_deploy.controller import G1Controller
from ..wbc_deploy.policies.heft import HeftPolicy, default_reference
from ..wbc_deploy.roban_sim import RobanPhysicsPlant

TILT_FALL_DEG = 45.0
MIN_PELVIS_Z_FALL_M = 0.45


def _tilt_deg(q_wxyz: np.ndarray) -> float:
    return float(np.degrees(tilt_rad_from_quat_wxyz(q_wxyz)))


def run_stand_case(duration_s: float = 6.0) -> dict:
    """Direct HeftPolicy -> RobanPhysicsPlant neutral standing check."""
    policy = HeftPolicy(preview_s=0.16)
    plant = RobanPhysicsPlant(cfg=policy.config, spec=policy.spec)
    policy.reset()
    plant.reset()
    n_ticks = max(1, int(round(duration_s / policy.control_dt_s)))
    substeps = max(1, int(round(policy.control_dt_s / plant.dt)))
    ref = default_reference(cfg=policy.config)

    tilts, zs, ms = [], [], []
    fall_reason = None
    fall_s = None
    for k in range(n_ticks):
        t_s = k * policy.control_dt_s
        st = plant.read_state(t_s)
        t0 = time.perf_counter()
        q_des = policy.step(st, ref)
        ms.append((time.perf_counter() - t0) * 1e3)
        plant.step_pd(q_des, policy.kp, policy.kd, n_substeps=substeps)
        pos, quat = plant.root_pose()
        td = _tilt_deg(quat)
        tilts.append(td)
        zs.append(float(pos[2]))
        if fall_reason is None and (td >= TILT_FALL_DEG or float(pos[2]) < MIN_PELVIS_Z_FALL_M or plant.non_foot_floor_contact()):
            fall_reason = "tilt" if td >= TILT_FALL_DEG else ("pelvis_low" if float(pos[2]) < MIN_PELVIS_Z_FALL_M else "non_foot_contact")
            fall_s = round(t_s, 3)

    t_arr = np.asarray(tilts)
    return {
        "case": "stand",
        "duration_s": float(duration_s),
        "survived": fall_reason is None,
        "fall_reason": fall_reason,
        "fall_s": fall_s,
        "max_tilt_deg": round(float(t_arr.max()), 3),
        "p95_tilt_deg": round(float(np.percentile(t_arr, 95)), 3),
        "min_pelvis_z_m": round(float(min(zs)), 4),
        "policy_ms": latency_summary(ms),
    }


def run_walk_csv_case(settle_steps: int = 25, preview_s: float = 0.16) -> dict:
    """Official 50 Hz HEFT walking CSV -> causal HeftPolicy -> RobanPhysicsPlant."""
    policy = HeftPolicy(preview_s=preview_s)
    plant = RobanPhysicsPlant(cfg=policy.config, spec=policy.spec)
    refs = load_heft_deploy_references(asset_path("heft_roban_s17_walk_csv", verify=True), dt_s=policy.control_dt_s)
    substeps = max(1, int(round(policy.control_dt_s / plant.dt)))

    policy.reset()
    plant.reset(root_pos=[0.0, 0.0, float(refs[0].root_pos_m[2])], q_joints=refs[0].joint_pos_rad)
    p0 = plant.root_pose()[0].copy()

    # Pre-feed initial frames for settle + preview buffer priming (strictly causal)
    schedule = [refs[0]] * int(settle_steps) + refs
    tilts, zs, errs, ms = [], [], [], []
    fall_reason = None
    fall_s = None
    for k, ref in enumerate(schedule):
        t_s = k * policy.control_dt_s
        st = plant.read_state(t_s)
        t0 = time.perf_counter()
        q_des = policy.step(st, ref)
        ms.append((time.perf_counter() - t0) * 1e3)
        plant.step_pd(q_des, policy.kp, policy.kd, n_substeps=substeps)
        pos, quat = plant.root_pose()
        td = _tilt_deg(quat)
        tilts.append(td)
        zs.append(float(pos[2]))
        if k >= settle_steps:
            errs.append(plant.read_state(t_s).q - ref.joint_pos_rad)
        if fall_reason is None and (td >= TILT_FALL_DEG or float(pos[2]) < MIN_PELVIS_Z_FALL_M or plant.non_foot_floor_contact()):
            fall_reason = "tilt" if td >= TILT_FALL_DEG else ("pelvis_low" if float(pos[2]) < MIN_PELVIS_Z_FALL_M else "non_foot_contact")
            fall_s = round(t_s, 3)

    p1 = plant.root_pose()[0].copy()
    t_arr = np.asarray(tilts)
    rmse = float(np.sqrt(np.mean(np.square(np.asarray(errs))))) if errs else math.nan
    return {
        "case": "walk_csv",
        "frames": len(refs),
        "duration_s": round(len(refs) * policy.control_dt_s, 3),
        "survived": fall_reason is None,
        "fall_reason": fall_reason,
        "fall_s": fall_s,
        "xy_displacement_m": round(float(np.linalg.norm(p1[:2] - p0[:2])), 4),
        "max_tilt_deg": round(float(t_arr.max()), 3),
        "p95_tilt_deg": round(float(np.percentile(t_arr, 95)), 3),
        "min_pelvis_z_m": round(float(min(zs)), 4),
        "joint_rmse_rad": round(rmse, 4),
        "policy_ms": latency_summary(ms),
    }


def run_live_replay_controller_case(
    *,
    asset_name: str = "live_frames_dqzero",
    start: int = 7900,
    seconds: float = 20.0,
    preview_s: float = 0.16,
    ramp_mode: str = "handoff",
) -> dict:
    """Recorded 3D skeletons -> KeypointIKRetargeter(roban_s17) -> G1Controller(HeftPolicy) -> RobanPhysicsPlant.

    `ramp_mode='handoff'` matches `tools/walking_benchmark.py`: keeps `check_ramp_self_collision=True` and all
    safety/alignment/clutch monitors intact while using `ramp_to_stance_s=0.2, gain_ramp_s=0.0,
    arm_adducted_threshold_rad=0.0` because MuJoCo has no gantry rope during a 2 s open-loop gain ramp.
    """
    import copy
    from ..eval.datasets import iter_live_frame_log
    from ..retargeting.keypoint_ik import KeypointIKRetargeter

    if ramp_mode not in ("handoff", "open_loop"):
        raise ValueError(f"ramp_mode must be 'handoff' or 'open_loop', got {ramp_mode!r}")

    n_frames = int(round(seconds * 30.0)) + 1
    skeletons = [f.skeleton for f in iter_live_frame_log(asset_name, start=start, stop=start + n_frames)]
    rt = KeypointIKRetargeter("retarget_keypoint_ik_roban_s17")
    rt.reset()
    refs: list[RobotReference] = []
    rt_ms: list[float] = []
    status_counts: dict[str, int] = {}
    for sk in skeletons:
        t0 = time.perf_counter()
        r = rt.step(sk)
        rt_ms.append((time.perf_counter() - t0) * 1e3)
        r.validate(n_joints=21)
        refs.append(r)
        status_counts[r.status] = status_counts.get(r.status, 0) + 1

    tracked_idx = [i for i, r in enumerate(refs) if r.status == "tracking"]
    if len(tracked_idx) < 5:
        return {"case": "live_replay", "error": "fewer than 5 tracked frames", "status_counts": status_counts}
    i0 = tracked_idx[0]
    t_ref = np.array([refs[i].t_capture_s for i in range(i0, len(refs))], dtype=np.float64)
    stream_refs = refs[i0:]
    t_ref0 = float(t_ref[0])
    stream_dur = float(t_ref[-1] - t_ref0)

    policy = HeftPolicy(preview_s=preview_s)
    ctrl_cfg = copy.deepcopy(load_config("wbc_controller_roban_s17"))
    if ramp_mode == "handoff":
        ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.2
        ctrl_cfg["startup"]["gain_ramp_s"] = 0.0
        ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = 0.0
    spec = load_robot_spec("robot_roban_s17_21dof")
    plant = RobanPhysicsPlant(cfg=policy.config, spec=spec)
    plant.reset()
    ctrl = G1Controller(policy, stage="ground", control="policy", cfg=ctrl_cfg, spec=spec, t_start_s=0.0)

    cmd_dt = 0.002  # 500 Hz matching RobanPhysicsPlant dt
    policy_decim = int(round(policy.control_dt_s / cmd_dt))
    ramp_and_stance_s = 1.5 if ramp_mode == "handoff" else 3.5
    total_s = ramp_and_stance_s + stream_dur
    n_cmd = int(round(total_s / cmd_dt))

    tilts, zs, pol_ms = [], [], []
    engaged_t: float | None = None
    track_ticks = 0
    fall_reason = None
    fall_s = None
    p0 = plant.root_pose()[0].copy()

    for step_idx in range(n_cmd):
        t_s = (step_idx + 1) * cmd_dt
        st = plant.read_state(t_s)
        cmd = ctrl.command_tick(st, t_s)
        if step_idx % policy_decim == 0:
            # Map stream into policy time after ramp_and_stance_s
            if t_s < ramp_and_stance_s:
                k_ref = 0
            else:
                k_ref = int(np.searchsorted(t_ref, t_ref0 + (t_s - ramp_and_stance_s) + 1e-9, side="right") - 1)
                k_ref = min(max(k_ref, 0), len(stream_refs) - 1)
            src_ref = stream_refs[k_ref]
            bus_ref = RobotReference(
                seq=src_ref.seq,
                t_capture_s=src_ref.t_capture_s,
                t_host_publish_s=t_s,
                root_pos_m=src_ref.root_pos_m.copy(),
                root_quat_wxyz=src_ref.root_quat_wxyz.copy(),
                joint_pos_rad=src_ref.joint_pos_rad.copy(),
                root_lin_vel_m_s=src_ref.root_lin_vel_m_s.copy(),
                root_ang_vel_rad_s=src_ref.root_ang_vel_rad_s.copy(),
                joint_vel_rad_s=src_ref.joint_vel_rad_s.copy(),
                status=src_ref.status,
                source=src_ref.source,
            )
            if ctrl.phase == "STANCE" and engaged_t is None and ctrl.alignment_status.passed:
                ctrl.request_engage()
            t0 = time.perf_counter()
            diag = ctrl.policy_tick(st, bus_ref, t_s)
            pol_ms.append((time.perf_counter() - t0) * 1e3)
            if diag.get("phase") in ("CLUTCH", "TRACK"):
                if engaged_t is None:
                    engaged_t = round(t_s, 3)
                if diag.get("phase") == "TRACK":
                    track_ticks += 1
        if cmd is not None:
            plant.step_command(cmd, n_substeps=1)
        pos, quat = plant.root_pose()
        td = _tilt_deg(quat)
        tilts.append(td)
        zs.append(float(pos[2]))
        if fall_reason is None and (td >= TILT_FALL_DEG or float(pos[2]) < MIN_PELVIS_Z_FALL_M or plant.non_foot_floor_contact()):
            fall_reason = "tilt" if td >= TILT_FALL_DEG else ("pelvis_low" if float(pos[2]) < MIN_PELVIS_Z_FALL_M else "non_foot_contact")
            fall_s = round(t_s, 3)
        if ctrl.phase == "DAMPING":
            break

    p1 = plant.root_pose()[0].copy()
    t_arr = np.asarray(tilts)
    return {
        "case": "live_replay",
        "asset": asset_name,
        "start": start,
        "stream_duration_s": round(stream_dur, 3),
        "simulated_s": round(len(tilts) * cmd_dt, 3),
        "survived": fall_reason is None and ctrl.damping_reason is None,
        "controller_phase": ctrl.phase,
        "damping_reason": ctrl.damping_reason,
        "engaged_at_s": engaged_t,
        "track_ticks": track_ticks,
        "fall_reason": fall_reason,
        "fall_s": fall_s,
        "xy_displacement_m": round(float(np.linalg.norm(p1[:2] - p0[:2])), 4),
        "max_tilt_deg": round(float(t_arr.max()), 3),
        "p95_tilt_deg": round(float(np.percentile(t_arr, 95)), 3),
        "min_pelvis_z_m": round(float(min(zs)), 4),
        "retarget_status_counts": status_counts,
        "retarget_ms": latency_summary(rt_ms),
        "policy_ms": latency_summary(pol_ms),
        "controller_events": ctrl.events[:20],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="stand,walk_csv,live_replay", help="comma-separated: stand,walk_csv,live_replay")
    ap.add_argument("--asset", default="live_frames_dqzero")
    ap.add_argument("--start", type=int, default=7900)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--preview-s", type=float, default=0.16)
    ap.add_argument("--ramp-mode", choices=("handoff", "open_loop"), default="handoff")
    ap.add_argument("--run-name", default=None)
    a = ap.parse_args(argv)

    cases = [c.strip() for c in a.cases.split(",") if c.strip()]
    run_dir = output_dir("roban_closed_loop", a.run_name or time.strftime("%Y%m%d_%H%M%S"))
    results = {}
    for c in cases:
        if c == "stand":
            results[c] = run_stand_case()
        elif c == "walk_csv":
            results[c] = run_walk_csv_case(preview_s=a.preview_s)
        elif c == "live_replay":
            results[c] = run_live_replay_controller_case(
                asset_name=a.asset, start=a.start, seconds=a.seconds, preview_s=a.preview_s, ramp_mode=a.ramp_mode
            )
        else:
            raise ValueError(f"unknown case {c!r}")
        print(json.dumps({c: results[c]}, indent=2, default=str), flush=True)

    summary = {
        "label": "SIMULATION ONLY: Leju Roban S17 (21 DoF) + HEFT + 500 Hz MuJoCo RobanPhysicsPlant.",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
    }
    out_path = run_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("summary:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
