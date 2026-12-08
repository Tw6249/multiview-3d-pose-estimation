"""Full replay chain of g1_teleop, video to physics: the reference stream a vision-process run PUBLISHED (MAMMA, an
MPI-INF-3DHP sequence or a raw recording: FrameBundle -> 3A / 3B 2D -> triangulation -> One Euro -> gate -> GMR -> bus,
tools/run_vision.py, its log.npz) -> the controller's reference path -> TWIST policy -> the controller's target slew
limit -> MuJoCo physics (TWIST's MJCF / PD / gains). New file; --path controller since 2026-11-12.

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.vision_to_physics --run mamma_3a_gmr [--use cmp_keypoint_ik]
      [--path controller|legacy] [--ref-filter ema|ema2 --ref-ema-tau-s 0.2] [--video] [--run-name N]

Input:   outputs/g1_teleop/vision/<run>/log.npz written by the vision process: per frame the PUBLISHED reference q36_pub /
         dq35_pub with its status pub_status, t_capture_s (video / camera time). --use cmp_<name> takes a comparison
         retargeter's q36 instead (logged, never published; same skeleton stream).
Paths:   controller (default): at each 50 Hz policy tick the newest frame (zero-order hold on the capture times; the
         ~9 ms processing latency of the vision process is not modelled) is the bus reference, valid iff its status is
         in contracts VALID_TRACKING_STATUS; it goes through wbc_deploy/reference_guard.PolicyReferencePath built from
         configs/wbc_controller.json (control "policy": low-pass, velocities from the conditioned pose, loss fallback =
         hold for hold_s, return to stance, recovery blend), i.e. the code G1Controller.policy_tick runs; the policy
         target then passes the controller's TargetSlewLimiter (safety.max_target_rate_rad_s). --ref-filter /
         --ref-ema-tau-s override reference_conditioning.per_control.policy for A/B runs (tau 0 = off).
         legacy (the behaviour before 2026-11-12, kept for comparisons): non-tracking frames hold the last tracked
         reference, causal low-pass, box5 velocities, no fallback timing, no slew limit.
         Both start with 1 s of TWIST's default reference and a 1 s blend to the stream (the controller's CLUTCH).
Output:  outputs/g1_teleop/closed_loop/<run-name>/summary.json (+ traces npz, optional mp4: kinematic reference left,
         physics right, loss-fallback status drawn when not tracking). summary.shake_index_deg = RMS of the > 5 Hz part
         of the physics joint angles (non-wrist policy joints) per 0.5 s window: what a viewer sees as shaking.
Scope:   SIMULATION ONLY. Not the G1Controller state machine (alignment gate, clutch, safety monitors): the
         default alignment gate passed 0 % of 1 s windows on recorded references (wbc_core report) - an open decision,
         not something this tool hides. Uses TWIST's own plant (its wrist-roll joint chatters numerically: no armature,
         kd = 1 at dt = 1 ms). Not SONIC.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")          # before the first mujoco import (closed_loop_replay note)

import numpy as np                                                                       # noqa: E402

from ..assets import OUTPUT_ROOT, output_dir                                             # noqa: E402
from ..config import load_config                                                         # noqa: E402
from ..contracts.conventions import heading_quat_wxyz, yaw_from_quat_wxyz               # noqa: E402
from ..contracts.messages import VALID_TRACKING_STATUS, RobotReference                  # noqa: E402
from ..contracts.robot_spec import load_robot_spec                                       # noqa: E402
from ..eval.metrics import rms_above_cutoff, windowed_hf_rms                             # noqa: E402
from .closed_loop_replay import render_side_by_side                                      # noqa: E402
from .twist_sim_check import (PLANT_VARIANTS, ReplaySchedule, TwistPlant, blend_reference, causal_velocities,  # noqa: E402
                              initial_joints, prepare_sim_assets, run_case)


def tracked_stream(log: dict, use: str | None) -> tuple[np.ndarray, np.ndarray, dict]:
    """legacy path: frames from the first tracked one on, non-tracked frames replaced by the last tracked one."""
    if use:
        q = np.asarray(log[f"{use}_q36"], dtype=np.float64)
        st = np.asarray(log[f"{use}_rt_status"]).astype(str)
    else:
        q = np.asarray(log["q36_pub"], dtype=np.float64)
        st = np.asarray(log["pub_status"]).astype(str)
    t_all = np.asarray(log["t_capture_s"], dtype=np.float64)
    t, out, last = [], [], None
    for k in range(t_all.size):
        if st[k] == "tracking" and np.all(np.isfinite(q[k])):
            last = q[k].copy()
        if last is not None:
            t.append(t_all[k])
            out.append(last.copy())
    counts = {s: int(np.sum(st == s)) for s in sorted(set(st.tolist()))}
    return np.asarray(t), np.asarray(out), counts


def published_stream(log: dict, use: str | None) -> dict:
    """controller path: every frame from the first tracked one on, with its own status (nothing held here)."""
    if use:
        q = np.asarray(log[f"{use}_q36"], dtype=np.float64)
        st = np.asarray(log[f"{use}_rt_status"]).astype(str)
        dq = np.zeros((q.shape[0], q.shape[1] - 1))
    else:
        q = np.asarray(log["q36_pub"], dtype=np.float64)
        st = np.asarray(log["pub_status"]).astype(str)
        dq = np.asarray(log["dq35_pub"], dtype=np.float64)
    t = np.asarray(log["t_capture_s"], dtype=np.float64)
    valid = np.isin(st, VALID_TRACKING_STATUS) & np.all(np.isfinite(q), axis=1) & np.all(np.isfinite(dq), axis=1)
    if not valid.any():
        raise SystemExit("no tracked frame in the run")
    k0 = int(np.flatnonzero(valid)[0])
    counts = {s: int(np.sum(st == s)) for s in sorted(set(st.tolist()))}
    return {"t": t[k0:], "q36": q[k0:], "dq35": dq[k0:], "valid": valid[k0:], "status": st[k0:], "counts": counts}


class ControllerPathSchedule:
    """Policy-time reference through wbc_deploy/reference_guard.PolicyReferencePath (module docstring). Called once per
    policy tick with strictly increasing tau; frame k = newest frame with t[k] - t[0] <= tau - start_s (frame 0 before
    start_s, so the path is warm when the blend ends). Returns (RobotReference, frame index or -1 during hold / blend)
    and records the fallback status of every tick in .fallback_status."""

    def __init__(self, stream: dict, default_ref: RobotReference, ctrl_cfg: dict, *, hold_s: float = 1.0,
                 blend_s: float = 1.0) -> None:
        from ..wbc_deploy.reference_guard import PolicyReferencePath
        self.t, self.q36, self.dq35, self.valid = stream["t"], stream["q36"], stream["dq35"], stream["valid"]
        self.default_ref = default_ref
        self.hold_s, self.blend_s = float(hold_s), float(blend_s)
        self.stance_q36 = default_ref.to_q36()
        self.path = PolicyReferencePath(ctrl_cfg, "policy", default_ref.joint_pos_rad.copy(),
                                        float(default_ref.root_pos_m[2]))
        self.fallback_status: list[str] = []

    @property
    def start_s(self) -> float:
        return self.hold_s + self.blend_s

    @property
    def duration_s(self) -> float:
        return self.start_s + float(self.t[-1] - self.t[0])

    def __call__(self, tau: float, seq: int) -> tuple[RobotReference, int]:
        if tau < self.start_s:
            k = 0
        else:
            k = int(np.searchsorted(self.t, self.t[0] + (tau - self.start_s) + 1e-9, side="right") - 1)
            k = min(max(k, 0), self.t.size - 1)
        valid = bool(self.valid[k])
        q_in = self.q36[k].copy() if valid else self.stance_q36.copy()
        if valid:
            q_in[3:7] /= np.linalg.norm(q_in[3:7])
        dq_in = self.dq35[k] if valid else np.zeros(self.dq35.shape[1])
        frame_t = self.start_s + float(self.t[k] - self.t[0]) if valid else tau      # policy clock, as the controller
        q, dq, fb = self.path.step(q_in, dq_in, frame_t, tau, valid)
        self.fallback_status.append(fb)
        ref = RobotReference(seq=int(seq), t_capture_s=float(self.t[k]), t_host_publish_s=math.nan,
                             root_pos_m=q[0:3].copy(), root_quat_wxyz=q[3:7] / np.linalg.norm(q[3:7]),
                             joint_pos_rad=q[7:].copy(), root_lin_vel_m_s=dq[0:3].copy(),
                             root_ang_vel_rad_s=dq[3:6].copy(), joint_vel_rad_s=dq[6:].copy(), status="tracking",
                             source="replay")
        if tau < self.hold_s:
            return self.default_ref, -1
        if tau < self.start_s:
            return blend_reference(self.default_ref, ref, (tau - self.hold_s) / self.blend_s, seq=seq), -1
        return ref, k


def controller_config(a, policy=None, spec=None) -> dict:
    """configs/wbc_controller.json bound to ``policy`` with --ref-filter / --ref-ema-tau-s overrides."""
    from ..wbc_deploy.policy_binding import bind_policy_controller_config
    cfg = copy.deepcopy(load_config("wbc_controller"))
    if policy is not None:
        cfg = bind_policy_controller_config(cfg, policy, spec=spec)
    if a.ref_ema_tau_s is not None:
        rc = cfg["reference_conditioning"]
        pc = rc.setdefault("per_control", {}).setdefault("policy", {})
        pc["mode"] = a.ref_filter if a.ref_ema_tau_s > 0.0 else "off"
        pc["q_ema_tau_s"] = float(a.ref_ema_tau_s)
    if a.fallback is not None:
        cfg["loss_fallback"]["mode"] = a.fallback
    return cfg


def slew_filter(ctrl_cfg: dict):
    """The controller's TargetSlewLimiter as a run_case target filter."""
    from ..wbc_deploy.reference_guard import TargetSlewLimiter
    safety = ctrl_cfg["safety"]
    lo, hi = safety.get("target_rate_dt_clip_s", [0.005, 0.10])
    lim = TargetSlewLimiter(
        float(safety.get("max_target_rate_rad_s", 12.0)),
        dt_min_s=float(lo),
        dt_max_s=float(hi),
        per_joint_max_rate_rad_s=safety.get("per_joint_max_target_rate_rad_s"),
    )
    state = {"q": None, "t": None, "clipped": 0}

    def f(q_des: np.ndarray, tau: float) -> np.ndarray:
        q, clipped = lim.limit(q_des, state["q"], None if state["t"] is None else tau - state["t"])
        state["q"], state["t"] = q.copy(), tau
        state["clipped"] += int(clipped)
        return q
    f.state = state
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="vision run name under outputs/g1_teleop/vision/")
    ap.add_argument("--use", default=None, help="cmp_<retargeter> to follow a comparison stream instead")
    ap.add_argument("--path", choices=("controller", "legacy"), default="controller")
    ap.add_argument("--ref-ema-tau-s", type=float, default=None,
                    help="override the policy conditioning tau (s); default: configs/wbc_controller.json; 0 = off")
    ap.add_argument("--ref-filter", choices=("ema", "ema2"), default="ema",
                    help="with --ref-ema-tau-s: ema = first-order; ema2 = critically damped 2nd order")
    ap.add_argument("--fallback", choices=("hold_cosine", "natural"), default=None,
                    help="controller path: override loss_fallback.mode of configs/wbc_controller.json (A/B runs)")
    ap.add_argument("--start-hold-s", type=float, default=1.0,
                    help="seconds of TWIST's default reference before the blend to the stream (default 1.0; other "
                         "values shift the replay against the policy's gait phase: run-to-run sensitivity checks)")
    ap.add_argument("--policy", choices=("twist2", "twist", "yahmp", "sonic", "sonic_lowlat"), default="twist2")
    ap.add_argument("--preview-s", type=float, default=None, help="override causal preview buffer delay (s, SONIC)")
    ap.add_argument("--plant-variant", choices=PLANT_VARIANTS, default=None,
                    help="TwistPlant variant (default: policy controller_adaptation.sim.plant_variant)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--run-name", default=None)
    a = ap.parse_args(argv)
    from ..runtime.vision_process import load_log
    from ..wbc_deploy.policies import load_policy
    from ..wbc_deploy.policy_binding import policy_sim_plant_variant, validate_sim_plant_for_policy
    from .twist_sim_check import _sim_cfg

    log = load_log(OUTPUT_ROOT / "vision" / a.run / "log.npz")
    policy, cfg, default_reference = load_policy(a.policy, sim=True, preview_s=a.preview_s)
    spec = load_robot_spec(cfg.get("robot_config", "robot_g1_29dof"))
    xml, _ = prepare_sim_assets(cfg)
    sim_cfg = _sim_cfg(cfg)
    plant_variant = (
        policy_sim_plant_variant(policy)
        if a.plant_variant is None
        else validate_sim_plant_for_policy(policy, a.plant_variant)
    )
    ctrl_cfg = controller_config(a, policy=policy, spec=spec)
    target_filter = None
    if a.path == "legacy":
        t, q36_raw, counts = tracked_stream(log, a.use)
        if t.size < 10:
            raise SystemExit(f"only {t.size} tracked samples in {a.run}")
        rc = ctrl_cfg["reference_conditioning"]
        pol = {**rc, **rc.get("per_control", {}).get("policy", {})}
        tau = float(pol.get("q_ema_tau_s", 0.0)) if pol.get("mode", "off") in ("ema", "ema2") else 0.0
        q36 = q36_raw
        if tau > 0.0:
            from ..wbc_deploy.reference_guard import CascadedReferencePoseFilter, CausalReferencePoseFilter
            f = (CascadedReferencePoseFilter if pol["mode"] == "ema2" else CausalReferencePoseFilter)(tau)
            q36 = np.asarray([f.step(q36_raw[k], float(t[k]), True) for k in range(t.size)])
        vel = causal_velocities(t, q36, "box5")
        dref = default_reference(root_xy=q36[0, 0:2], yaw_rad=yaw_from_quat_wxyz(q36[0, 3:7]))
        sched = ReplaySchedule(t=t, q36=q36, vel=vel, default_ref=dref, source="replay", hold_s=float(a.start_hold_s))
        path_info = {"path": "legacy", "q_ema_tau_s": tau, "mode": pol.get("mode")}
    else:
        stream = published_stream(log, a.use)
        t, q36_raw, counts = stream["t"], stream["q36"], stream["counts"]
        dref = default_reference(root_xy=q36_raw[0, 0:2], yaw_rad=yaw_from_quat_wxyz(q36_raw[0, 3:7]))
        sched = ControllerPathSchedule(stream, dref, ctrl_cfg, hold_s=float(a.start_hold_s))
        target_filter = slew_filter(ctrl_cfg)
        path_info = {"path": "controller", **sched.path.describe(),
                     "plant_variant": plant_variant,
                     "max_target_rate_rad_s": float(ctrl_cfg["safety"].get("max_target_rate_rad_s", 12.0))}
    plant = TwistPlant(xml, cfg, spec, variant=plant_variant)
    policy.reset()
    q0 = q36_raw[0]
    res = run_case(f"vision_to_physics:{a.run}", policy, plant, sched, sched.duration_s, eval_start_s=sched.start_s,
                   init_root_pos=[float(q0[0]), float(q0[1]), float(sim_cfg["initial_root_pos_m"][2])],
                   init_root_quat=heading_quat_wxyz(q0[3:7]), init_q29=initial_joints(cfg, spec),
                   target_filter=target_filter)
    s = dict(res.summary)
    tr = res.traces
    ev = tr["t"] >= sched.start_s
    names = [spec.joint_names[i] for i in policy.policy_sdk_idx]
    body = [k for k, n in enumerate(names) if "wrist" not in n]
    phy = tr["q23"][ev][:, body]
    fed = tr["ref_q23"][ev][:, body]
    nonwrist = [i for i, n in enumerate(spec.joint_names) if "wrist" not in n]
    pub_ok = np.all(np.isfinite(q36_raw), axis=1)
    if a.path == "controller":
        pub_ok &= stream["valid"]
    both = pub_ok[1:] & pub_ok[:-1]
    pub_step = np.degrees(np.abs(np.diff(q36_raw[:, 7:], axis=0))[:, nonwrist].max(axis=1))[both]
    shake = np.degrees(windowed_hf_rms(phy, 50.0, 0.5, 5.0))
    fed_step = np.degrees(np.abs(np.diff(fed, axis=0)).max(axis=1))
    fb = np.asarray(getattr(sched, "fallback_status", []))
    s.update(vision_run=a.run, stream="published" if not a.use else a.use, status_counts=counts, **path_info,
             tracked_seconds=float(t[-1] - t[0]),
             reference_raw_gt5hz_rad=float(np.sqrt(np.mean(rms_above_cutoff(q36_raw[:, 7:][:, nonwrist], 30.0, 5.0) ** 2))),
             published_step_deg={"p99": float(np.percentile(pub_step, 99)) if pub_step.size else None,
                                 "max": float(pub_step.max()) if pub_step.size else None,
                                 "frames_gt_20_pct": float(100 * np.mean(pub_step > 20)) if pub_step.size else None},
             policy_reference_step_deg={"p99": float(np.percentile(fed_step, 99)), "max": float(fed_step.max())},
             physics_gt5hz_rad=float(np.sqrt(np.mean(rms_above_cutoff(phy, 50.0, 5.0) ** 2))),
             shake_index_deg={"window_s": 0.5, "median": float(np.median(shake)), "p90": float(np.percentile(shake, 90)),
                              "max": float(shake.max()), "windows": int(shake.size),
                              "windows_gt_0p5": int(np.sum(shake > 0.5)), "windows_gt_1": int(np.sum(shake > 1.0)),
                              "worst_window_start_s": float(sched.start_s + 0.5 * int(np.argmax(shake)))},
             fallback_status_counts={k: int(np.sum(fb == k)) for k in sorted(set(fb.tolist()))} if fb.size else None,
             slew_clipped_steps=None if target_filter is None else int(target_filter.state["clipped"]))
    run_dir = output_dir("closed_loop", a.run_name or f"v2p_{a.run}{'_' + a.use if a.use else ''}")
    np.savez_compressed(run_dir / "traces.npz", t_ref=t, q36_raw=q36_raw,
                        fallback_status=fb.astype("U24") if fb.size else np.zeros(0, "U24"),
                        **{k: v for k, v in tr.items() if isinstance(v, np.ndarray)})
    meta = {"label": "SIMULATION ONLY: video -> g1_teleop vision process (new perception) -> retargeter -> bus log -> "
                     f"{a.path} reference path -> TWIST -> MuJoCo (TWIST's plant). Bypasses the G1Controller state "
                     "machine (alignment gate / safety monitors). Not a real robot.",
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "summary.json").write_text(json.dumps({"meta": meta, "result": s}, indent=2, default=str), encoding="utf-8")
    if a.video:                                     # after summary.json: a render failure keeps the result
        labels = None
        if fb.size:
            labels = ["" if x == "tracking" else x.upper().replace("_", " ") for x in fb]
        render_side_by_side(run_dir / "physics.mp4", tr, None, t, sched, xml, cfg, spec, step_labels=labels)
    keep = ("stream", "path", "survived", "primary_reason", "tracked_seconds", "status_counts", "fallback_status_counts",
            "published_step_deg", "shake_index_deg", "slew_clipped_steps")
    print(json.dumps({k: s.get(k) for k in keep}, default=str))
    print(json.dumps({"tilt_deg": s.get("tilt_deg"), "joint_rmse_rad": s.get("joint_rmse_rad")}, default=str)[:400])
    print("summary:", run_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
