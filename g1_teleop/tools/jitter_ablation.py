"""Jitter ablation of the first g1_teleop closed loop (recorded skeletons -> retargeter -> TWIST -> MuJoCo). New file.

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.jitter_ablation [--seconds 120] [--start 7881]

Question: why does the robot shake in the GMR closed-loop video (tools/closed_loop_replay.py)? Every variant uses the
same recorded skeleton stream (asset live_frames_dqzero, old perception), the same TWIST policy and the SAME plant
(TWIST's own MJCF / PD / gains, unchanged: AGENTS.md forbids physics changes per branch). Variants change only the
retargeter configuration or add the controller's reference low-pass (first-order EMA, tau 0.2 s = the g1_teleop
controller default for policy control, configs/wbc_controller.json reference_conditioning; applied here at the 30 Hz
reference rate, the controller applies it at 50 Hz).
Metrics (offline, zero-phase analysis filters from eval.metrics; never applied to the data that drives the robot):
  reference: >5 Hz RMS per joint group (rad) at 30 Hz, fraction of frames where any non-wrist joint jumps > 0.5 rad;
  physics:   >5 Hz and 2-5 Hz RMS of the measured joints per group at 50 Hz, wrist-roll |dq| p95, tilt;
  tracking:  RMSE of the measured joints vs the UNFILTERED retargeter output at the best lag in [0, 0.6] s (so the
             cost of smoothing shows up as lag and error, not hidden by comparing against the smoothed reference).
Output: outputs/g1_teleop/closed_loop/jitter_ablation_<seconds>s/summary.json; table on stdout. SIMULATION ONLY.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np

from ..assets import output_dir
from ..config import load_config
from ..contracts.conventions import heading_quat_wxyz, yaw_from_quat_wxyz
from ..contracts.robot_spec import load_robot_spec
from ..eval.datasets import iter_live_frame_log
from ..eval.metrics import band_rms, best_lag, latency_summary, rms_above_cutoff, resample_zoh
from .twist_sim_check import ReplaySchedule, TwistPlant, causal_velocities, initial_joints, prepare_sim_assets, run_case

GROUPS29 = {"legs": list(range(0, 12)), "waist": [12, 13, 14], "arms": [15, 16, 17, 18, 22, 23, 24, 25],
            "wrists": [19, 20, 21, 26, 27, 28]}


def make_retargeter(kind: str, overrides: dict | None):
    if kind == "keypoint_ik":
        from ..retargeting.keypoint_ik import KeypointIKRetargeter
        return KeypointIKRetargeter()
    from ..retargeting.gmr_backend import GmrRetargeter
    cfg = copy.deepcopy(load_config("retarget_gmr"))
    for k, v in (overrides or {}).items():
        if isinstance(v, dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return GmrRetargeter(cfg)


def stream(kind, overrides, skeletons):
    r = make_retargeter(kind, overrides)
    t, q, ms, last = [], [], [], None
    for sk in skeletons:
        a = time.perf_counter()
        ref = r.step(sk)
        ms.append((time.perf_counter() - a) * 1e3)
        if ref.status == "tracking":
            last = ref.to_q36()
        if last is not None:
            t.append(float(sk.t_capture_s))
            q.append(last.copy())
    return np.asarray(t), np.asarray(q), latency_summary(ms)


def ema(t, q36, tau):
    from ..wbc_deploy.reference_guard import CausalReferencePoseFilter
    f = CausalReferencePoseFilter(tau)
    return np.asarray([f.step(q36[k], float(t[k]), True) for k in range(t.size)])


def ref_metrics(q36, fs=30.0):
    j = q36[:, 7:]
    out = {g: float(np.sqrt(np.mean(rms_above_cutoff(j[:, idx], fs, 5.0) ** 2))) for g, idx in GROUPS29.items()}
    body = [i for i in range(29) if i not in GROUPS29["wrists"]]
    jumps = np.abs(np.diff(j, axis=0))
    out["frames_body_jump_gt_0.5rad"] = float(np.mean(np.any(jumps[:, body] > 0.5, axis=1)))
    out["frames_wrist_jump_gt_0.5rad"] = float(np.mean(np.any(jumps[:, GROUPS29["wrists"]] > 0.5, axis=1)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--start", type=int, default=7881)
    ap.add_argument("--asset", default="live_frames_dqzero")
    ap.add_argument("--policy", choices=("twist2", "twist"), default="twist2")
    a = ap.parse_args(argv)
    from ..wbc_deploy.policies import load_policy
    from .twist_sim_check import _sim_cfg

    skeletons = [f.skeleton for f in iter_live_frame_log(a.asset, start=a.start, stop=a.start + int(a.seconds * 30) + 1)]
    policy, cfg, default_reference = load_policy(a.policy, sim=True)
    spec = load_robot_spec(cfg.get("robot_config", "robot_g1_29dof"))
    xml, _ = prepare_sim_assets(cfg)
    q_init = initial_joints(cfg, spec)
    sim_cfg = _sim_cfg(cfg)
    pidx = policy.policy_sdk_idx
    names23 = [spec.joint_names[i] for i in pidx]
    g23 = {g: [k for k, n in enumerate(names23) if spec.index(n) in idx] for g, idx in GROUPS29.items() if g != "wrists"}

    retargeters = {
        "gmr": ("gmr", None),
        "gmr_hand_pos_only": ("gmr", {"rotation_weight_scale": {"hand": 0.0}}),
        "gmr_hand_foot_pos_only": ("gmr", {"rotation_weight_scale": {"hand": 0.0, "foot": 0.0}}),
        "gmr_no_self_collision": ("gmr", {"self_collision_enabled": False}),
        "keypoint_ik": ("keypoint_ik", None),
    }
    variants = [("gmr", None), ("gmr_hand_pos_only", None), ("gmr_hand_foot_pos_only", None),
                ("gmr_no_self_collision", None), ("keypoint_ik", None),
                ("gmr", 0.2), ("gmr_hand_pos_only", 0.2), ("keypoint_ik", 0.2)]
    streams = {}
    results = {}
    for rname, tau in variants:
        if rname not in streams:
            streams[rname] = stream(*retargeters[rname], skeletons)
        t, q_raw, ms = streams[rname]
        q_fed = q_raw if tau is None else ema(t, q_raw, tau)
        vel = causal_velocities(t, q_fed, "box5")
        dref = default_reference(root_xy=q_fed[0, 0:2], yaw_rad=yaw_from_quat_wxyz(q_fed[0, 3:7]))
        sched = ReplaySchedule(t=t, q36=q_fed, vel=vel, default_ref=dref, source="replay")
        plant = TwistPlant(xml, cfg, spec)
        policy.reset()
        res = run_case(rname, policy, plant, sched, sched.duration_s, eval_start_s=sched.start_s,
                       init_root_pos=[float(q_fed[0, 0]), float(q_fed[0, 1]), float(sim_cfg["initial_root_pos_m"][2])],
                       init_root_quat=heading_quat_wxyz(q_fed[0, 3:7]), init_q29=q_init)
        tr, s = res.traces, res.summary
        ev = tr["t"] >= sched.start_s
        phy = tr["q23"][ev]
        # tracking vs the UNFILTERED retarget output (zero-order hold on capture time)
        t_cap = t[0] + (tr["t"][ev] - sched.start_s)
        raw23 = resample_zoh(t, q_raw[:, 7:][:, pidx], t_cap)
        ok = np.all(np.isfinite(raw23), axis=1)
        lag, rmse = best_lag(raw23[ok], phy[ok], 50.0, 0.6)
        name = rname + ("" if tau is None else f"+ema{tau:g}")
        results[name] = {
            "reference_30hz": ref_metrics(q_fed),
            "physics_gt5hz_rad": {g: float(np.sqrt(np.mean(rms_above_cutoff(phy[:, i], 50.0, 5.0) ** 2))) for g, i in g23.items()},
            "physics_2to5hz_rad": {g: float(np.sqrt(np.mean(band_rms(phy[:, i], 50.0, 2.0, 5.0) ** 2))) for g, i in g23.items()},
            "wrist_roll_dq_p95_rad_s": float(np.percentile(np.abs(tr["wrist_roll_dq"][ev]), 95)),
            "survived": bool(s.get("survived")), "fall": s.get("primary_reason"),
            "tilt_deg_p95": float(np.percentile(tr["tilt_deg"][ev], 95)),
            "rmse_vs_unfiltered_ref_rad": rmse, "best_lag_s": lag, "retarget_ms": ms,
        }
        r = results[name]
        print(f"{name:30s} ref>5Hz legs {r['reference_30hz']['legs']:.3f} arms {r['reference_30hz']['arms']:.3f} "
              f"wrists {r['reference_30hz']['wrists']:.3f} body-jump>0.5 {100*r['reference_30hz']['frames_body_jump_gt_0.5rad']:4.1f}% | "
              f"phys>5Hz legs {r['physics_gt5hz_rad']['legs']:.4f} arms {r['physics_gt5hz_rad']['arms']:.4f} | "
              f"phys2-5Hz legs {r['physics_2to5hz_rad']['legs']:.4f} arms {r['physics_2to5hz_rad']['arms']:.4f} | "
              f"survived {r['survived']} tilt95 {r['tilt_deg_p95']:.1f} | rmse {rmse:.3f} @ {lag:.2f}s | "
              f"retarget p50 {ms['p50']:.1f} ms", flush=True)
    out = output_dir("closed_loop", f"jitter_ablation_{int(a.seconds)}s")
    meta = {"label": "SIMULATION ONLY. Same skeletons (old perception, live_frames_dqzero), same TWIST plant for every "
                     "variant; only retargeter config / reference EMA differ.", "start": a.start, "seconds": a.seconds,
            "vel_mode": "box5", "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
    print("summary:", out / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
