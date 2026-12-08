"""First physics closed loop of g1_teleop: recorded live-camera skeletons -> retargeter (GMR default, keypoint_ik
baseline) -> TWIST policy -> MuJoCo physics (TWIST's own MJCF, PD and gains). New file.

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.closed_loop_replay [--retargeter gmr|keypoint_ik|both]
      [--asset live_frames_dqzero] [--start 7881] [--seconds 60] [--vel-mode raw|box5|zero] [--video] [--run-name N]

Input:   a recorded live frame log of the 2026-11-11 session (asset live_frames_dqzero: Skeleton3D of the OLD perception
         S2 + S3 kalman, 30 Hz, one operator; eval.datasets.iter_live_frame_log). Frames from --start (default 7881 =
         120 frames before the operator calibration of that run, so calibration happens inside the replay).
Chain:   Skeleton3D -> Retargeter.step -> RobotReference (only status "tracking" is used; calibrating /
         no_valid_reference frames keep the previous tracked reference, i.e. a hold, before the first tracked frame the
         TWIST default standing reference) -> root / joint velocities by causal differences (tools.twist_sim_check
         causal_velocities, --vel-mode) -> TWIST policy (wbc_deploy/policies/twist.py, ONNX) at 50 Hz -> TwistPlant
         (1 kHz MuJoCo, TWIST PD, torque limits). Retargeting runs on the whole stream first (it is causal, so this equals
         running it online at 30 Hz); the policy consumes it with a zero-order hold on capture time.
Output:  outputs/g1_teleop/closed_loop/<run>/summary.json (+ traces npz): per retargeter survival, first fall time and
         reason, tilt, joint RMSE vs the reference at the best lag, retarget ms p50 / p99, status counts; optional mp4
         (kinematic reference left, physics right).
Scope:   SIMULATION ONLY on TWIST's plant. Not SONIC, not the g1_teleop state machine (G1Controller with alignment gate),
         not new perception (the skeletons come from the old pipeline's log), not a real robot. It is the first
         end-to-end physics run of the new retargeting + policy code, nothing more.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

# MuJoCo picks its GL backend when the package is first imported (twist_sim_check imports it below), so a headless
# shell must select EGL here; setting it inside render_side_by_side came too late (gladLoadGL error, 2026-11-12).
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np                                                                       # noqa: E402

from ..assets import output_dir
from ..config import load_config
from ..contracts.conventions import heading_quat_wxyz, yaw_from_quat_wxyz
from ..contracts.robot_spec import load_robot_spec
from ..eval.datasets import iter_live_frame_log
from ..eval.metrics import latency_summary
from .twist_sim_check import (ReplaySchedule, TwistPlant, causal_velocities, initial_joints, prepare_sim_assets,
                              run_case)


def build_retargeter(name: str, hand_rotation: bool | None = None):
    """GMR as configured, or with its hand rotation tasks off (--no-hand-rotation: rotation_weight_scale.hand = 0, the
    hand frames from index / pinky MCP keypoints then only steer the wrist POSITION; measured 2026-11-12 in
    tools/jitter_ablation.py: wrist >5 Hz jitter 0.117 -> 0.005 rad)."""
    if name == "gmr":
        import copy
        from ..retargeting.gmr_backend import GmrRetargeter
        cfg = copy.deepcopy(load_config("retarget_gmr"))
        if hand_rotation is not None:
            cfg["rotation_weight_scale"] = {**cfg.get("rotation_weight_scale", {}), "hand": 1.0 if hand_rotation else 0.0}
        return GmrRetargeter(cfg)
    if name == "keypoint_ik":
        from ..retargeting.keypoint_ik import KeypointIKRetargeter
        return KeypointIKRetargeter()
    raise ValueError(f"unknown retargeter {name!r}")


def retarget_stream(name: str, skeletons, hand_rotation: bool | None = None) -> dict:
    """Run the retargeter over the stream; returns tracked samples (t, q36) with holds, plus statistics."""
    r = build_retargeter(name, hand_rotation)
    t, q, status, ms = [], [], [], []
    last = None
    for sk in skeletons:
        a = time.perf_counter()
        ref = r.step(sk)
        ms.append((time.perf_counter() - a) * 1e3)
        ref.validate()
        status.append(ref.status)
        if ref.status == "tracking":
            last = ref.to_q36()
        if last is not None:
            t.append(float(sk.t_capture_s))
            q.append(last.copy())
    counts = {s: status.count(s) for s in sorted(set(status))}
    first_track = next((i for i, s in enumerate(status) if s == "tracking"), None)
    return {"t": np.asarray(t), "q36": np.asarray(q), "status_counts": counts, "first_tracking_index": first_track,
            "retarget_ms": latency_summary(ms)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retargeter", choices=("gmr", "keypoint_ik", "both"), default="both")
    ap.add_argument("--asset", default="live_frames_dqzero")
    ap.add_argument("--start", type=int, default=7881)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--vel-mode", choices=("raw", "box5", "zero"), default="box5")
    ap.add_argument("--hand-rotation", action="store_true",
                    help="GMR only: force 6D hand tasks (rotation_weight_scale.hand = 1) instead of the configured "
                         "default (position-only since 2026-11-12, see configs/retarget_gmr.json)")
    rc = load_config("wbc_controller")["reference_conditioning"]
    tau_default = float({**rc, **rc.get("per_control", {}).get("policy", {})}.get("q_ema_tau_s", 0.0))
    ap.add_argument("--ref-ema-tau-s", type=float, default=tau_default,
                    help="causal first-order low-pass of the reference (s) before the policy; default = the g1_teleop "
                         f"controller's policy conditioning (configs/wbc_controller.json, {tau_default} s); 0 = off")
    ap.add_argument("--ref-filter", choices=("ema", "ema2"), default="ema",
                    help="ema = first-order (controller default); ema2 = critically damped 2nd order "
                         "(wbc_deploy/reference_guard.CascadedReferencePoseFilter), same tau per stage")
    ap.add_argument("--policy", choices=("twist2", "twist"), default="twist2")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--run-name", default=None)
    a = ap.parse_args(argv)

    from ..wbc_deploy.policies import load_policy
    from .twist_sim_check import _sim_cfg
    n_frames = int(round(a.seconds * 30.0)) + 1
    skeletons = [f.skeleton for f in iter_live_frame_log(a.asset, start=a.start, stop=a.start + n_frames)]
    policy, cfg, default_reference = load_policy(a.policy, sim=True)
    spec = load_robot_spec(cfg.get("robot_config", "robot_g1_29dof"))
    xml, _ = prepare_sim_assets(cfg)
    q_init = initial_joints(cfg, spec)
    sim_cfg = _sim_cfg(cfg)
    run_dir = output_dir("closed_loop", a.run_name or time.strftime("%Y%m%d_%H%M%S"))
    names = ["gmr", "keypoint_ik"] if a.retargeter == "both" else [a.retargeter]
    results = {}
    for name in names:
        stream = retarget_stream(name, skeletons, hand_rotation=True if a.hand_rotation else None)
        if stream["t"].size < 2:
            results[name] = {"error": "retargeter produced fewer than 2 tracked frames", **stream}
            continue
        t, q36 = stream["t"], stream["q36"]
        q36_raw = q36
        if a.ref_ema_tau_s > 0.0:
            from ..wbc_deploy.reference_guard import CascadedReferencePoseFilter, CausalReferencePoseFilter
            f = (CascadedReferencePoseFilter if a.ref_filter == "ema2" else CausalReferencePoseFilter)(a.ref_ema_tau_s)
            q36 = np.asarray([f.step(q36[k], float(t[k]), True) for k in range(t.size)])
        vel = causal_velocities(t, q36, a.vel_mode)
        yaw0 = yaw_from_quat_wxyz(q36[0, 3:7])
        dref = default_reference(root_xy=q36[0, 0:2], yaw_rad=yaw0)
        sched = ReplaySchedule(t=t, q36=q36, vel=vel, default_ref=dref, source="replay")
        plant = TwistPlant(xml, cfg, spec)
        policy.reset()
        init_pos = [float(q36[0, 0]), float(q36[0, 1]), float(sim_cfg["initial_root_pos_m"][2])]
        res = run_case(f"closed_loop:{name}", policy, plant, sched, sched.duration_s, eval_start_s=sched.start_s,
                       init_root_pos=init_pos, init_root_quat=heading_quat_wxyz(q36[0, 3:7]), init_q29=q_init)
        summ = dict(res.summary)
        summ.update(retargeter=name, status_counts=stream["status_counts"], retarget_ms=stream["retarget_ms"],
                    first_tracking_frame=stream["first_tracking_index"], tracked_seconds=float(t[-1] - t[0]),
                    vel_mode=a.vel_mode, hand_rotation_forced=bool(a.hand_rotation), ref_ema_tau_s=a.ref_ema_tau_s,
                    ref_filter=a.ref_filter)
        results[name] = summ
        np.savez_compressed(run_dir / f"{name}_traces.npz", t_ref=t, q36_ref=q36, q36_raw=q36_raw,
                            **{k: v for k, v in res.traces.items() if isinstance(v, np.ndarray)})
        if a.video:
            render_side_by_side(run_dir / f"{name}.mp4", res.traces, q36, t, sched, xml, cfg, spec)
        keep = ("completed", "primary_fall_s", "primary_reason", "tilt_deg_p50_p95_max", "joint_rmse_best_lag_rad",
                "best_lag_s", "status_counts", "retarget_ms")
        print(json.dumps({name: {k: summ.get(k) for k in keep if k in summ}}, default=str), flush=True)
    meta = {"label": "SIMULATION ONLY: recorded skeletons (old perception) -> g1_teleop retargeter -> TWIST -> MuJoCo "
                     "(TWIST's plant). Not SONIC, not the g1_teleop state machine, not a real robot.",
            "asset": a.asset, "start": a.start, "frames": len(skeletons), "seconds": a.seconds, "vel_mode": a.vel_mode,
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "summary.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2, default=str),
                                          encoding="utf-8")
    print("summary:", run_dir / "summary.json")
    return 0


def render_side_by_side(path, traces: dict, q36_ref, t_ref, sched, xml, cfg, spec, width=480, height=480, fps=25,
                        step_labels=None):
    """Left: kinematic reference (what the robot is asked to do). Right: physics G1 (what TWIST + MuJoCo did).
    step_labels: optional text per policy step drawn under the left title (e.g. the loss-fallback status)."""
    import cv2
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(xml))
    data_ref, data_phy = mujoco.MjData(model), mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height, width)
    plant = TwistPlant(xml, cfg, spec)
    qadr, sdk_idx = plant.qadr, plant.sdk_idx
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * width, height))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 3.0, 150.0, -15.0
    tt = np.asarray(traces["t"])
    step = max(1, int(round(1.0 / (fps * (tt[1] - tt[0]))))) if tt.size > 1 else 1
    pidx = _policy_sdk_idx(cfg, spec)          # SDK index of each of the 23 policy joints (wrists drawn at 0)
    try:
        for k in range(0, tt.size, step):
            ref_k = traces["ref_root_pos"][k], traces["ref_root_quat"][k]
            for d, root, quat, q23_src in ((data_ref, ref_k[0], ref_k[1], traces["ref_q23"][k]),
                                           (data_phy, traces["pelvis_pos"][k], traces["pelvis_quat"][k],
                                            traces["q23"][k])):
                d.qpos[:] = 0.0
                d.qpos[0:3], d.qpos[3:7] = root, quat
                full = np.zeros(29)
                full[pidx] = q23_src
                d.qpos[qadr] = full[sdk_idx]
                mujoco.mj_kinematics(model, d)
            frames = []
            for d, label in ((data_ref, "reference (kinematic)"), (data_phy, "TWIST + MuJoCo (physics)")):
                cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.6]
                renderer.update_scene(d, camera=cam)
                img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                cv2.putText(img, f"{label}  t={tt[k]:6.2f}s", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                            1, cv2.LINE_AA)
                if step_labels is not None and d is data_ref and step_labels[k]:
                    cv2.putText(img, str(step_labels[k]), (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 200, 255), 2,
                                cv2.LINE_AA)
                frames.append(img)
            writer.write(np.hstack(frames))
    finally:
        writer.release()
        renderer.close()
    out_p = Path(path)
    if out_p.suffix.lower() == ".mp4" and out_p.is_file() and out_p.stat().st_size > 0:
        import shutil
        import subprocess
        gst = shutil.which("gst-launch-1.0")
        if gst:
            webm_p = out_p.with_suffix(".webm")
            subprocess.run(
                [gst, "-q", "filesrc", f"location={out_p}", "!", "decodebin", "!", "videoconvert", "!",
                 "video/x-raw,format=I420", "!", "vp8enc", "deadline=1", "cpu-used=8", "threads=8",
                 "target-bitrate=3500000", "keyframe-max-dist=60", "!", "webmmux", "!",
                 "filesink", f"location={webm_p}"],
                capture_output=True, check=False, timeout=180,
            )


def _policy_sdk_idx(cfg, spec):
    names = cfg["policy"]["joint_names"] if "policy" in cfg and "joint_names" in cfg["policy"] else None
    if names is None:
        from ..wbc_deploy.policies.twist import TwistPolicy
        return TwistPolicy().policy_sdk_idx
    return spec.indices(names)


if __name__ == "__main__":
    raise SystemExit(main())
