"""Offline MuJoCo closed-loop ablation for SONIC v1.1 on recorded real-experiment reference streams:
  1. Reproduces real-robot `q_cmd` >5 Hz jitter and waist saturation by injecting observation noise (`dq`, `gyro`, `quat`).
  2. Evaluates observation filtering (`dq` / `gyro` EMA) and command-side suppression (`q_cmd` EMA, tighter slew limit).

Usage:
  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.sonic_noise_ablation --segment run12_seg2_09 --seconds 30

Inputs:
  - Curated segment manifest JSON (`outputs/g1_robot/sonic_valid_segments_20261116.json`)
  - Vision `log.npz` (`q36_pub`, `dq35_pub`, `pub_status`, `t_capture_s`)
Outputs:
  - JSON report (`outputs/g1_robot/sonic_ablation_<segment>.json`) with per-case survival, tilt, joint RMSE, lag,
    >5 Hz RMS of `q_cmd` and `q`, waist range, `|q_cmd - q|`, and torque saturation fraction.
Scope:
  - SIMULATION ONLY (MuJoCo TwistPlant, 1 ms PGS). Does not modify real-robot configurations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np                                                                       # noqa: E402
from scipy.spatial.transform import Rotation                                             # noqa: E402

from ..contracts.conventions import heading_quat_wxyz, tilt_rad_from_quat_wxyz, yaw_from_quat_wxyz  # noqa: E402
from ..contracts.messages import VALID_TRACKING_STATUS, RobotState                       # noqa: E402
from ..contracts.robot_spec import load_robot_spec                                       # noqa: E402
from ..eval.metrics import best_lag, rms_above_cutoff                                    # noqa: E402
from ..runtime.vision_process import load_log                                            # noqa: E402
from ..wbc_deploy.policies import load_policy                                            # noqa: E402
from ..wbc_deploy.policy_binding import policy_sim_plant_variant                         # noqa: E402
from .twist_sim_check import TwistPlant, _sim_cfg, initial_joints, prepare_sim_assets    # noqa: E402
from .vision_to_physics import ControllerPathSchedule, controller_config, slew_filter    # noqa: E402


def _run_one_case(task: dict) -> dict:
    seg = task["seg"]
    seconds = float(task["seconds"])
    cfg_case = task["case"]

    log = load_log(Path(seg["vision_dir"]) / "log.npz")
    f0 = int(seg["vision_frame_start"])
    f1_full = int(seg["vision_frame_end"]) + 1
    max_frames = int(round((seconds + 4.0) * 30.0))
    f1 = min(f1_full, f0 + max_frames)

    q = np.asarray(log["q36_pub"][f0:f1], dtype=np.float64)
    dq = np.asarray(log["dq35_pub"][f0:f1], dtype=np.float64)
    st = np.asarray(log["pub_status"][f0:f1]).astype(str)
    t_cap = np.asarray(log["t_capture_s"][f0:f1], dtype=np.float64)
    valid = np.isin(st, VALID_TRACKING_STATUS) & np.all(np.isfinite(q), axis=1) & np.all(np.isfinite(dq), axis=1)
    stream = {"t": t_cap, "q36": q, "dq35": dq, "valid": valid, "status": st, "counts": {}}

    class _A:
        ref_ema_tau_s = cfg_case.get("ref_tau")
        ref_filter = "ema"
        fallback = None

    policy, cfg, default_reference = load_policy("sonic", sim=True, preview_s=float(seg["preview_s"]))
    spec = load_robot_spec(cfg.get("robot_config", "robot_g1_29dof"))
    xml, _ = prepare_sim_assets(cfg)
    sim_cfg = _sim_cfg(cfg)
    plant_var = policy_sim_plant_variant(policy)
    ctrl_cfg = controller_config(_A(), policy=policy, spec=spec)
    if cfg_case.get("slew_max") is not None:
        ctrl_cfg["safety"]["max_target_rate_rad_s"] = float(cfg_case["slew_max"])

    dref = default_reference(root_xy=q[0, 0:2], yaw_rad=yaw_from_quat_wxyz(q[0, 3:7]))
    sched = ControllerPathSchedule(stream, dref, ctrl_cfg, hold_s=1.0, blend_s=1.0)
    tf = slew_filter(ctrl_cfg)
    plant = TwistPlant(xml, cfg, spec, variant=plant_var)
    plant.reset(
        [float(q[0, 0]), float(q[0, 1]), float(sim_cfg["initial_root_pos_m"][2])],
        heading_quat_wxyz(q[0, 3:7]),
        initial_joints(cfg, spec),
    )
    policy.reset()

    rng = np.random.default_rng(42)
    sigma_dq = float(cfg_case.get("sigma_dq", 0.0))
    sigma_gyro = float(cfg_case.get("sigma_gyro", 0.0))
    sigma_rot = float(cfg_case.get("sigma_rot", 0.0))
    dq_ema_tau = float(cfg_case.get("dq_ema_tau", 0.0))
    gyro_ema_tau = float(cfg_case.get("gyro_ema_tau", 0.0))
    cmd_ema_tau = float(cfg_case.get("cmd_ema_tau", 0.0))
    waist_cmd_ema_tau = float(cfg_case.get("waist_cmd_ema_tau", 0.0))

    dt = 0.02
    sim_dur = min(sched.duration_s, sched.start_s + seconds)
    n_steps = int(round(sim_dur / dt))

    dq_filt = None
    gyro_filt = None
    cmd_filt = None
    waist_filt = None
    cmds, qs, refs, tilts = [], [], [], []
    fall_s = None
    fall_reason = None

    for k in range(n_steps):
        tau = k * dt
        s_true = plant.read_state(tau)
        dq_obs = s_true.dq + (rng.normal(0.0, sigma_dq, size=29) if sigma_dq > 0 else 0.0)
        gyro_obs = s_true.gyro_body + (rng.normal(0.0, sigma_gyro, size=3) if sigma_gyro > 0 else 0.0)
        quat_obs = s_true.quat_wxyz
        if sigma_rot > 0:
            r_true = Rotation.from_quat(quat_obs[[1, 2, 3, 0]])
            r_pert = r_true * Rotation.from_rotvec(rng.normal(0.0, sigma_rot, size=3))
            xyzw = r_pert.as_quat()
            quat_obs = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])

        if dq_ema_tau > 0:
            a_dq = dt / (dq_ema_tau + dt)
            dq_filt = dq_obs.copy() if dq_filt is None else (1.0 - a_dq) * dq_filt + a_dq * dq_obs
            dq_in = dq_filt
        else:
            dq_in = dq_obs

        if gyro_ema_tau > 0:
            a_g = dt / (gyro_ema_tau + dt)
            gyro_filt = gyro_obs.copy() if gyro_filt is None else (1.0 - a_g) * gyro_filt + a_g * gyro_obs
            gyro_in = gyro_filt
        else:
            gyro_in = gyro_obs

        s_obs = RobotState(t_rx_s=s_true.t_rx_s, q=s_true.q.copy(), dq=dq_in, quat_wxyz=quat_obs, gyro_body=gyro_in)
        ref, _ = sched(tau, k)
        tgt = tf(policy.step(s_obs, ref), tau)

        if cmd_ema_tau > 0:
            a_c = dt / (cmd_ema_tau + dt)
            cmd_filt = tgt.copy() if cmd_filt is None else (1.0 - a_c) * cmd_filt + a_c * tgt
            tgt_apply = cmd_filt.copy()
        else:
            tgt_apply = tgt.copy()

        if waist_cmd_ema_tau > 0:
            a_w = dt / (waist_cmd_ema_tau + dt)
            w_cur = tgt_apply[12:15].copy()
            waist_filt = w_cur if waist_filt is None else (1.0 - a_w) * waist_filt + a_w * w_cur
            tgt_apply[12:15] = waist_filt

        if tau >= sched.start_s - 1e-9:
            cmds.append(tgt_apply.copy())
            qs.append(s_true.q.copy())
            refs.append(np.asarray(ref.joint_pos_rad).copy())
            _, pquat = plant.pelvis_pose()
            tilts.append(float(np.degrees(tilt_rad_from_quat_wxyz(pquat))))

        contact = plant.non_foot_floor_contact()
        if fall_s is None and (contact is not None or (tilts and tilts[-1] >= 45.0)):
            fall_s = round(tau, 2)
            fall_reason = f"floor:{contact}" if contact else f"tilt:{tilts[-1]:.1f}"
            break
        plant.step_pd(tgt_apply, policy.kp, policy.kd, 20)

    cmds, qs, refs, tilts = map(np.asarray, (cmds, qs, refs, tilts))
    nonw = list(range(0, 19)) + list(range(22, 26))
    lag_max = max(0.5, float(getattr(policy, "preview_s", 0.0) or 0.0) + 0.5)
    lag_s, rmse = best_lag(refs[:, nonw], qs[:, nonw], 50.0, lag_max) if len(qs) > 50 else (float("nan"), float("nan"))
    lag0_rmse = float(np.sqrt(np.mean((refs[:, nonw] - qs[:, nonw]) ** 2))) if len(qs) else float("nan")

    groups = {
        "legs": list(range(0, 12)),
        "waist_rp": [13, 14],
        "arms": [15, 16, 17, 18, 22, 23, 24, 25],
    }
    cmd_gt5 = {}
    q_gt5 = {}
    track_err = {}
    for g, gi in groups.items():
        if len(cmds) > 25:
            cmd_gt5[g] = round(float(np.sqrt(np.mean(rms_above_cutoff(cmds[:, gi], 50.0, 5.0) ** 2))), 4)
            q_gt5[g] = round(float(np.sqrt(np.mean(rms_above_cutoff(qs[:, gi], 50.0, 5.0) ** 2))), 4)
            track_err[g] = round(float(np.mean(np.abs(cmds[:, gi] - qs[:, gi]))), 4)
        else:
            cmd_gt5[g] = q_gt5[g] = track_err[g] = float("nan")

    sat = plant.n_sat_steps / max(1, plant.n_steps)
    return {
        "name": cfg_case["name"],
        "params": {k: v for k, v in cfg_case.items() if k != "name"},
        "survived": fall_s is None,
        "fall_s": fall_s,
        "fall_reason": fall_reason,
        "eval_s": round(len(qs) * dt, 2),
        "tilt_p95_deg": round(float(np.percentile(tilts, 95)), 2) if len(tilts) else None,
        "tilt_max_deg": round(float(tilts.max()), 2) if len(tilts) else None,
        "lag0_rmse_rad": round(lag0_rmse, 4),
        "best_lag_ms": round(lag_s * 1000.0, 1),
        "best_lag_rmse_rad": round(rmse, 4),
        "cmd_gt5hz_rad": cmd_gt5,
        "q_gt5hz_rad": q_gt5,
        "abs_cmd_minus_q_rad": track_err,
        "waist_roll_cmd_range": [round(float(cmds[:, 13].min()), 3), round(float(cmds[:, 13].max()), 3)],
        "waist_pitch_cmd_range": [round(float(cmds[:, 14].min()), 3), round(float(cmds[:, 14].max()), 3)],
        "waist_limit_hit_frac": round(float(np.mean(np.any(np.abs(cmds[:, 13:15]) >= 0.515, axis=1))), 4),
        "torque_sat_max": round(float(np.max(sat)), 5),
        "slew_clipped_steps": int(tf.state["clipped"]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("outputs/g1_robot/sonic_valid_segments_20261116.json"))
    ap.add_argument("--segment", default="run12_seg2_09")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    payload = json.loads(a.manifest.read_text(encoding="utf-8"))
    seg = next((s for s in payload["valid_segments"] if s["segment_id"] == a.segment), None)
    if seg is None:
        raise SystemExit(f"Unknown segment {a.segment!r}")

    noise = {"sigma_dq": 0.30, "sigma_gyro": 0.10, "sigma_rot": 0.015}
    cases = [
        {"name": "00_clean_baseline"},
        {"name": "01_noisy_baseline", **noise},
        {"name": "02_noisy_dq_ema_20ms", **noise, "dq_ema_tau": 0.02},
        {"name": "03_noisy_dq_ema_40ms", **noise, "dq_ema_tau": 0.04},
        {"name": "04_noisy_dq_gyro_ema_20ms", **noise, "dq_ema_tau": 0.02, "gyro_ema_tau": 0.02},
        {"name": "05_noisy_cmd_ema_15ms", **noise, "cmd_ema_tau": 0.015},
        {"name": "06_noisy_cmd_ema_30ms", **noise, "cmd_ema_tau": 0.030},
        {"name": "07_noisy_cmd_ema_50ms", **noise, "cmd_ema_tau": 0.050},
        {"name": "08_noisy_slew_12", **noise, "slew_max": 12.0},
        {"name": "09_noisy_dq20_gyro20_cmd15", **noise, "dq_ema_tau": 0.02, "gyro_ema_tau": 0.02, "cmd_ema_tau": 0.015},
        {"name": "10_clean_cmd_ema_20ms", "cmd_ema_tau": 0.020},
        {"name": "11_noisy_waist_cmd_ema_30ms", **noise, "waist_cmd_ema_tau": 0.030},
    ]

    tasks = [{"seg": seg, "seconds": a.seconds, "case": c} for c in cases]
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        results = list(ex.map(_run_one_case, tasks))

    out_p = a.out or Path(f"outputs/g1_robot/sonic_ablation_{a.segment}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"segment": seg, "seconds": a.seconds, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    for r in results:
        print(
            f"{r['name']:28s} | surv={str(r['survived']):5s} fall={str(r['fall_s']):5s} "
            f"| tilt={r['tilt_p95_deg']}/{r['tilt_max_deg']}° | rmse={r['best_lag_rmse_rad']}@{r['best_lag_ms']:.0f}ms "
            f"| cmd>5Hz(L/W/A)={r['cmd_gt5hz_rad']['legs']:.4f}/{r['cmd_gt5hz_rad']['waist_rp']:.4f}/{r['cmd_gt5hz_rad']['arms']:.4f} "
            f"| w_hit={100*r['waist_limit_hit_frac']:4.1f}% | |err|_L/W={r['abs_cmd_minus_q_rad']['legs']:.4f}/{r['abs_cmd_minus_q_rad']['waist_rp']:.4f}"
        )
    print("saved:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
