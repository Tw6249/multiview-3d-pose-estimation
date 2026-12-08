"""Single-window 4-panel live camera-to-simulation visualizer (`DISPLAY=:1`, SIMULATION ONLY).

Architecture:
  - Dedicated 50 Hz physics/controller thread (`G1Controller` + `WholeBodyPolicy` + `TwistPlant` 1 ms PGS)
    runs lock-stepped at real-time 50 Hz without being blocked by OpenGL rendering.
  - Main thread composites and displays all 4 panels at ~30 Hz in one OpenCV window:
      1. Top-Left     : 4-camera mosaic + 2D keypoint detection (from `run_vision --live-preview`)
      2. Top-Right    : 3D skeleton detection (`Skeleton3D`)
      3. Bottom-Left  : Robot kinematics reference (`GMR` -> MuJoCo kinematics)
      4. Bottom-Right : Controller + MuJoCo closed-loop physics tracking (`Yahmp` / `Twist2` / `SONIC`)

Hotkeys in window:
  e       : manual engage
  r       : reset MuJoCo simulation & controller to standing
  d       : emergency DAMPING
  q / ESC : quit
"""
from __future__ import annotations

import argparse
import copy
import math
import os
from pathlib import Path
import threading
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from ..assets import REPO_ROOT  # noqa: E402
from ..bus.shm_seqlock import ShmReferenceSubscriber  # noqa: E402
from ..config import load_config  # noqa: E402
from ..contracts.conventions import heading_quat_wxyz, tilt_rad_from_quat_wxyz  # noqa: E402
from ..contracts.messages import RobotReference  # noqa: E402
from ..contracts.robot_spec import load_robot_spec  # noqa: E402
from ..wbc_deploy.controller import G1Controller  # noqa: E402
from ..wbc_deploy.policies import POLICY_NAMES, load_policy  # noqa: E402
from ..wbc_deploy.policy_binding import bind_policy_controller_config, policy_sim_plant_variant  # noqa: E402
from .twist_sim_check import TwistPlant, _sim_cfg, prepare_sim_assets  # noqa: E402

TILT_LIMIT_DEG = 45.0


def _read_vision_panels(
    jpg_path: Path,
    *,
    mw: int,
    hdr: int,
    panel_w: int,
    panel_h: int,
    prev_cam: np.ndarray | None,
    prev_skel: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read `run_vision --live-preview` JPEG and split into (4-cam+2D panel, 3D skeleton panel)."""
    if jpg_path.exists():
        img = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
        if img is not None and img.shape[0] > hdr + 10 and img.shape[1] > mw + 10:
            cam_p = cv2.resize(img[hdr:, :mw], (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
            skel_p = cv2.resize(img[hdr:, mw:], (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
            cv2.putText(cam_p, "1. 4-Camera Detection (2D Keypoints)", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 180), 2, cv2.LINE_AA)
            cv2.putText(skel_p, "2. 3D Skeleton Detection", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 180), 2, cv2.LINE_AA)
            return cam_p, skel_p

    if prev_cam is not None and prev_skel is not None:
        return prev_cam, prev_skel

    cam_b = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    skel_b = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    cv2.putText(cam_b, "Waiting for run_vision...", (20, panel_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(skel_b, "Waiting for Skeleton3D...", (20, panel_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
    return cam_b, skel_b


def _restamp_ref(raw_ref: RobotReference, t_sim: float) -> RobotReference:
    """Map real monotonic host publish time onto simulation clock preserving exact SHM age."""
    now_mono = time.monotonic()
    pub_mono = float(raw_ref.t_host_publish_s)
    age_s = max(0.0, now_mono - pub_mono) if math.isfinite(pub_mono) else 0.0
    return RobotReference(
        seq=int(raw_ref.seq),
        t_capture_s=float(raw_ref.t_capture_s),
        t_host_publish_s=max(0.0, t_sim - age_s),
        root_pos_m=raw_ref.root_pos_m.copy(),
        root_quat_wxyz=raw_ref.root_quat_wxyz.copy(),
        joint_pos_rad=raw_ref.joint_pos_rad.copy(),
        root_lin_vel_m_s=raw_ref.root_lin_vel_m_s.copy(),
        root_ang_vel_rad_s=raw_ref.root_ang_vel_rad_s.copy(),
        joint_vel_rad_s=raw_ref.joint_vel_rad_s.copy(),
        status=str(raw_ref.status),
        source=str(raw_ref.source),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=POLICY_NAMES, default="yahmp")
    ap.add_argument("--bus", default="g1_teleop_reference")
    ap.add_argument("--live-jpg", default=str(REPO_ROOT / "outputs" / "launcher" / "vision_live.jpg"))
    ap.add_argument("--strict-alignment", action="store_true", help="require 1s PoseAlignmentGate hold")
    ap.add_argument("--no-auto-engage", action="store_true", help="require pressing 'e' to engage")
    ap.add_argument("--panel-w", type=int, default=640)
    ap.add_argument("--panel-h", type=int, default=420)
    args = ap.parse_args(argv)

    vcfg = load_config("vision_process")["video"]
    tile_w = int(vcfg["tile_wh"][0])
    mw = 2 * tile_w
    hdr = int(vcfg.get("header_h", 36))

    spec = load_robot_spec()
    policy, pol_cfg, dref_fn = load_policy(args.policy, sim=True)
    plant_variant = policy_sim_plant_variant(policy)
    xml, _ = prepare_sim_assets(pol_cfg)

    ctrl_cfg = copy.deepcopy(bind_policy_controller_config(load_config("wbc_controller"), policy, spec=spec))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.2
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = 0.0
    if not args.strict_alignment:
        ctrl_cfg["pose_alignment"]["enabled"] = False

    plant = TwistPlant(xml, pol_cfg, spec, variant=plant_variant)
    dref = dref_fn()
    init_z = float(_sim_cfg(pol_cfg)["initial_root_pos_m"][2])

    data_kin = mujoco.MjData(plant.model)
    data_phy_vis = mujoco.MjData(plant.model)
    renderer = mujoco.Renderer(plant.model, args.panel_h, args.panel_w)
    cam_kin = mujoco.MjvCamera()
    cam_phy = mujoco.MjvCamera()
    for c in (cam_kin, cam_phy):
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.distance, c.azimuth, c.elevation = 2.8, 145.0, -15.0

    cmd_dt = 1.0 / float(ctrl_cfg["rates"]["command_hz"])   # 0.002 s (500 Hz)
    pol_every = int(round(float(ctrl_cfg["rates"]["command_hz"]) / float(ctrl_cfg["rates"]["policy_hz"])))  # 10 (50 Hz)
    pol_dt = cmd_dt * pol_every                              # 0.02 s
    substeps = int(round(cmd_dt / plant.dt))                 # 2 x 1 ms

    sub = ShmReferenceSubscriber(args.bus, validate=True)
    lock = threading.Lock()
    stop_ev = threading.Event()
    req_engage_ev = threading.Event()
    req_reset_ev = threading.Event()
    req_damp_ev = threading.Event()

    shared = {
        "phy_qpos": None,
        "kin_ref": dref,
        "has_bus": False,
        "phase": "WAIT_STATE",
        "fb": "",
        "tilt_deg": 0.0,
        "rmse_deg": 0.0,
        "t_sim": 0.0,
        "align_str": "",
        "fall_reason": None,
        "damp_reason": None,
    }

    def reset_sim():
        plant.reset([0.0, 0.0, init_z], heading_quat_wxyz(dref.root_quat_wxyz), spec.default_stance.copy())
        policy.reset()
        ctrl = G1Controller(policy, stage="ground", control="policy", cfg=ctrl_cfg, spec=spec, t_start_s=0.0)
        return ctrl, 0.0, False, None, None

    def physics_loop():
        ctrl, t_sim, engaged_req, fall_reason, fall_wall = reset_sim()
        last_ref: RobotReference | None = None
        next_wall = time.monotonic()

        while not stop_ev.is_set():
            if req_reset_ev.is_set():
                req_reset_ev.clear()
                ctrl, t_sim, engaged_req, fall_reason, fall_wall = reset_sim()

            raw_ref = sub.latest()
            if raw_ref is not None:
                last_ref = raw_ref

            if req_damp_ev.is_set():
                req_damp_ev.clear()
                ctrl.request_damping("operator_key", t_sim)

            if req_engage_ev.is_set():
                req_engage_ev.clear()
                if ctrl.phase == "STANCE":
                    ctrl.request_engage()
                    engaged_req = True

            fb_status = ""
            rmse_deg = 0.0
            for s_idx in range(pol_every):
                t_sim += cmd_dt
                state = plant.read_state(t_sim)
                if s_idx == 0:
                    bus_ref = _restamp_ref(last_ref, t_sim) if last_ref is not None else None
                    pdiag = ctrl.policy_tick(state, bus_ref, t_sim)
                    fb_status = str(pdiag.get("fallback", ""))
                    cref = pdiag.get("reference")
                    if cref is not None:
                        err = state.q[policy.policy_sdk_idx] - cref.joint_pos_rad[policy.policy_sdk_idx]
                        rmse_deg = float(np.degrees(np.sqrt(np.mean(err ** 2))))
                    if (not args.no_auto_engage) and (not engaged_req) and ctrl.phase == "STANCE":
                        if (not args.strict_alignment or ctrl.alignment_status.passed):
                            if bus_ref is not None and bus_ref.status == "tracking":
                                ctrl.request_engage()
                                engaged_req = True
                cmd = ctrl.command_tick(state, t_sim)
                if cmd is not None:
                    plant.step_pd(cmd.q, cmd.kp, cmd.kd, substeps)

                _, p_quat = plant.pelvis_pose()
                tilt_d = math.degrees(tilt_rad_from_quat_wxyz(p_quat))
                contact = plant.non_foot_floor_contact()
                if fall_reason is None and (contact is not None or tilt_d >= TILT_LIMIT_DEG):
                    fall_reason = f"floor ({contact})" if contact else f"tilt {tilt_d:.1f}deg"
                    fall_wall = time.monotonic()

            if fall_wall is not None and (time.monotonic() - fall_wall >= 1.5):
                ctrl, t_sim, engaged_req, fall_reason, fall_wall = reset_sim()

            _, p_quat = plant.pelvis_pose()
            tilt_d = math.degrees(tilt_rad_from_quat_wxyz(p_quat))
            al_str = "PASSED" if ctrl.alignment_status.passed else str(ctrl.alignment_status.reason)
            with lock:
                shared["phy_qpos"] = plant.data.qpos.copy()
                shared["kin_ref"] = last_ref if last_ref is not None else dref
                shared["has_bus"] = last_ref is not None
                shared["phase"] = ctrl.phase
                shared["fb"] = fb_status
                shared["tilt_deg"] = tilt_d
                shared["rmse_deg"] = rmse_deg
                shared["t_sim"] = t_sim
                shared["align_str"] = al_str
                shared["fall_reason"] = fall_reason
                shared["damp_reason"] = ctrl.damping_reason

            next_wall += pol_dt
            sleep_s = next_wall - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            elif sleep_s < -0.1:
                next_wall = time.monotonic()

    t_phys = threading.Thread(target=physics_loop, name="live-sim-50hz", daemon=True)
    t_phys.start()

    jpg_path = Path(args.live_jpg)
    win_name = f"G1 Live Monitor [{args.policy} | {plant_variant}] (e:engage r:reset d:damp q:quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 2 * args.panel_w, 2 * args.panel_h)

    prev_cam, prev_skel = None, None
    render_dt = 1.0 / 30.0

    try:
        while True:
            t0 = time.monotonic()
            cam_p, skel_p = _read_vision_panels(
                jpg_path, mw=mw, hdr=hdr, panel_w=args.panel_w, panel_h=args.panel_h,
                prev_cam=prev_cam, prev_skel=prev_skel,
            )
            prev_cam, prev_skel = cam_p, skel_p

            with lock:
                phy_qpos = None if shared["phy_qpos"] is None else shared["phy_qpos"].copy()
                kin_ref = shared["kin_ref"]
                has_bus = shared["has_bus"]
                ph = shared["phase"]
                fb = shared["fb"]
                tilt_d = shared["tilt_deg"]
                rmse_deg = shared["rmse_deg"]
                t_sim = shared["t_sim"]
                al_str = shared["align_str"]
                fall_reason = shared["fall_reason"]
                damp_reason = shared["damp_reason"]

            # Panel 3: Robot Kinematics Reference
            data_kin.qpos[:] = 0.0
            data_kin.qpos[0:3] = kin_ref.root_pos_m
            q_rw = kin_ref.root_quat_wxyz
            n_q = float(np.linalg.norm(q_rw))
            data_kin.qpos[3:7] = (q_rw / n_q) if n_q > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0])
            data_kin.qpos[plant.qadr] = kin_ref.joint_pos_rad[plant.sdk_idx]
            mujoco.mj_kinematics(plant.model, data_kin)
            cam_kin.lookat[:] = [float(data_kin.qpos[0]), float(data_kin.qpos[1]), 0.65]
            renderer.update_scene(data_kin, camera=cam_kin)
            kin_p = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            st_str = kin_ref.status if has_bus else "no_bus_ref"
            st_col = (60, 220, 80) if st_str == "tracking" else (40, 200, 255)
            cv2.putText(kin_p, "3. Robot Kinematics (GMR Ref)", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(kin_p, f"ref={st_str}  seq={int(kin_ref.seq)}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, st_col, 2, cv2.LINE_AA)

            # Panel 4: Controller + MuJoCo Physics Tracking
            if phy_qpos is not None:
                data_phy_vis.qpos[:] = phy_qpos
            mujoco.mj_kinematics(plant.model, data_phy_vis)
            cam_phy.lookat[:] = [float(data_phy_vis.qpos[0]), float(data_phy_vis.qpos[1]), 0.65]
            renderer.update_scene(data_phy_vis, camera=cam_phy)
            phy_p = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            ph_col = (60, 230, 80) if ph == "TRACK" else ((40, 210, 255) if ph in ("STANCE", "CLUTCH") else (60, 60, 255))
            cv2.putText(phy_p, f"4. Controller Tracking ({args.policy} + MuJoCo)", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(phy_p, f"phase={ph}  fb={fb}  tilt={tilt_d:.1f}deg  err={rmse_deg:.1f}deg", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, ph_col, 2, cv2.LINE_AA)
            if ph == "STANCE" and args.strict_alignment:
                cv2.putText(phy_p, f"align={al_str}", (10, 76),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 220, 255), 1, cv2.LINE_AA)
            if fall_reason is not None:
                cv2.putText(phy_p, f"FALL: {fall_reason} (auto-resetting...)", (10, 102),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 255), 2, cv2.LINE_AA)
            elif damp_reason is not None:
                cv2.putText(phy_p, f"DAMP: {damp_reason} (press 'r' to reset)", (10, 102),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 255), 2, cv2.LINE_AA)

            grid = np.vstack([np.hstack([cam_p, skel_p]), np.hstack([kin_p, phy_p])])
            cv2.imshow(win_name, grid)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("e"):
                req_engage_ev.set()
            elif key == ord("d"):
                req_damp_ev.set()
            elif key == ord("r"):
                req_reset_ev.set()

            rem = render_dt - (time.monotonic() - t0)
            if rem > 0.001:
                time.sleep(rem)
    finally:
        stop_ev.set()
        t_phys.join(timeout=1.0)
        sub.close()
        renderer.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
