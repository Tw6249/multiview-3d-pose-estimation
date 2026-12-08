"""Three-panel visualization for real-robot SONIC experiments:
  [Left]   Kinematic G1 reproducing the retargeted reference (`q36_pub` from vision `log.npz`)
  [Middle] Closed-loop SONIC simulation in MuJoCo (`SonicPolicy` + `TwistPlant` + `ControllerPathSchedule`)
  [Right]  Real G1 measured 29-DoF joint telemetry (`q` from `real_ground_sonic_*_log_*.jsonl`)

Usage:
  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.render_sonic_triple \\
      --segment run12_seg2_09

Inputs:
  - Curated segment manifest JSON (default: `outputs/g1_robot/sonic_valid_segments_20261116.json`)
  - Vision `log.npz` (`q36_pub`, `dq35_pub`, `pub_status`, `t_capture_s`, `t_host_publish_s`)
  - Real robot `*.jsonl` (`t_host_s`, `q`, `q_cmd`, `tau`, `tilt_deg`, `phase`)
Outputs:
  - Triple-panel `.mp4` (and `.webm` if `gst-launch-1.0` is available) plus a summary JSON next to it.
Frames / Units:
  - World W (+X forward, +Y left, +Z up, floor z=0); angles in rad, positions in m, tilt in deg, torque in Nm.
  - Note: Real G1 `.jsonl` logs 29-DoF `q` and scalar `tilt_deg` without global root `(x, y, z)` or root quaternion;
    Panel 3 renders all 29 measured joints on an upright pelvis at `(0, 0)` grounded so the lowest foot sole rests
    on `z = 0`, and explicitly labels this on screen.
Failure behavior:
  - Missing segment ID, missing log files, or empty overlap exits non-zero.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np                                                                       # noqa: E402

from ..config import load_config                                                         # noqa: E402
from ..contracts.conventions import heading_quat_wxyz, yaw_from_quat_wxyz               # noqa: E402
from ..contracts.messages import VALID_TRACKING_STATUS                                   # noqa: E402
from ..contracts.robot_spec import load_robot_spec                                       # noqa: E402
from ..runtime.vision_process import load_log                                            # noqa: E402
from ..wbc_deploy.policies import load_policy                                            # noqa: E402
from ..wbc_deploy.policy_binding import policy_sim_plant_variant                         # noqa: E402
from .twist_sim_check import TwistPlant, _sim_cfg, initial_joints, prepare_sim_assets, run_case  # noqa: E402
from .vision_to_physics import ControllerPathSchedule, controller_config, slew_filter    # noqa: E402


FOOT_SPHERE_RADIUS_M = 0.005


def _load_segment(manifest_path: Path, segment_id: str) -> dict:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    for seg in payload["valid_segments"]:
        if seg["segment_id"] == segment_id:
            return seg
    known = [s["segment_id"] for s in payload["valid_segments"]]
    raise SystemExit(f"Unknown segment_id {segment_id!r}. Known: {known}")


def _load_real_rows(jsonl_path: Path, row_start: int, row_end: int) -> dict[str, np.ndarray]:
    rows = []
    with jsonl_path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < row_start:
                continue
            if i > row_end:
                break
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"No rows loaded from {jsonl_path} [{row_start}:{row_end}]")
    return {
        "t_host_s": np.asarray([r["t_host_s"] for r in rows], dtype=np.float64),
        "t_s": np.asarray([r["t_s"] for r in rows], dtype=np.float64),
        "q": np.asarray([r["q"] for r in rows], dtype=np.float64),
        "q_cmd": np.asarray([r["q_cmd"] for r in rows], dtype=np.float64),
        "tau": np.asarray([r["tau"] for r in rows], dtype=np.float64),
        "tilt_deg": np.asarray([r["tilt_deg"] for r in rows], dtype=np.float64),
    }


def _simulate_sonic(seg: dict, preview_s: float) -> tuple[dict, dict, Path, dict, object]:
    log = load_log(Path(seg["vision_dir"]) / "log.npz")
    f0, f1 = int(seg["vision_frame_start"]), int(seg["vision_frame_end"]) + 1
    q = np.asarray(log["q36_pub"][f0:f1], dtype=np.float64)
    dq = np.asarray(log["dq35_pub"][f0:f1], dtype=np.float64)
    st = np.asarray(log["pub_status"][f0:f1]).astype(str)
    t_cap = np.asarray(log["t_capture_s"][f0:f1], dtype=np.float64)
    t_host = np.asarray(log["t_host_publish_s"][f0:f1], dtype=np.float64)
    valid = np.isin(st, VALID_TRACKING_STATUS) & np.all(np.isfinite(q), axis=1) & np.all(np.isfinite(dq), axis=1)
    if not valid.any():
        raise SystemExit("No valid tracking frames in selected vision slice")

    stream = {"t": t_cap, "q36": q, "dq35": dq, "valid": valid, "status": st, "counts": {}}

    class _Args:
        ref_ema_tau_s = None
        ref_filter = "ema"
        fallback = None

    policy, cfg, default_reference = load_policy("sonic", sim=True, preview_s=preview_s)
    spec = load_robot_spec(cfg.get("robot_config", "robot_g1_29dof"))
    xml, _ = prepare_sim_assets(cfg)
    sim_cfg = _sim_cfg(cfg)
    plant_variant = policy_sim_plant_variant(policy)
    ctrl_cfg = controller_config(_Args(), policy=policy, spec=spec)
    dref = default_reference(root_xy=q[0, 0:2], yaw_rad=yaw_from_quat_wxyz(q[0, 3:7]))
    sched = ControllerPathSchedule(stream, dref, ctrl_cfg, hold_s=1.0, blend_s=1.0)
    tf = slew_filter(ctrl_cfg)
    plant = TwistPlant(xml, cfg, spec, variant=plant_variant)
    policy.reset()
    res = run_case(
        f"sonic_triple:{seg['segment_id']}",
        policy,
        plant,
        sched,
        sched.duration_s,
        eval_start_s=sched.start_s,
        init_root_pos=[float(q[0, 0]), float(q[0, 1]), float(sim_cfg["initial_root_pos_m"][2])],
        init_root_quat=heading_quat_wxyz(q[0, 3:7]),
        init_q29=initial_joints(cfg, spec),
        target_filter=tf,
    )
    vis_slice = {"t_cap": t_cap, "t_host": t_host, "q36": q, "valid": valid, "status": st}
    return vis_slice, {"summary": res.summary, "traces": res.traces, "start_s": sched.start_s}, xml, cfg, spec


def _foot_sphere_geoms(model, plant: TwistPlant) -> list[int]:
    geoms = []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) in plant.foot_bodies and float(model.geom_size[g][0]) <= 0.01:
            geoms.append(g)
    return geoms


def render_triple_video(
    seg: dict,
    vis_slice: dict,
    sim_out: dict,
    real_rows: dict[str, np.ndarray],
    xml: Path,
    cfg: dict,
    spec,
    out_mp4: Path,
    *,
    width: int = 480,
    height: int = 480,
    fps: int = 25,
    preview_frame_png: Path | None = None,
    preview_s: float | None = None,
) -> Path | None:
    import cv2
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml))
    data_ref = mujoco.MjData(model)
    data_sim = mujoco.MjData(model)
    data_real = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height, width)
    plant = TwistPlant(xml, cfg, spec)
    qadr, sdk_idx = plant.qadr, plant.sdk_idx
    foot_geoms = _foot_sphere_geoms(model, plant)

    tr = sim_out["traces"]
    start_s = float(sim_out["start_s"])
    sim_t_all = np.asarray(tr["t"], dtype=np.float64)
    ev_mask = sim_t_all >= start_s - 1e-9
    sim_t = sim_t_all[ev_mask] - start_s
    sim_pos = np.asarray(tr["pelvis_pos"][ev_mask], dtype=np.float64)
    sim_quat = np.asarray(tr["pelvis_quat"][ev_mask], dtype=np.float64)
    sim_q29 = np.asarray(tr["q23"][ev_mask], dtype=np.float64)
    sim_tilt = np.asarray(tr["tilt_deg"][ev_mask], dtype=np.float64)

    vis_t = vis_slice["t_host"] - vis_slice["t_host"][0]
    vis_q36 = vis_slice["q36"]
    vis_valid = vis_slice["valid"]
    vis_st = vis_slice["status"]

    real_t = real_rows["t_host_s"] - float(seg["t_host_start"])
    real_q = real_rows["q"]
    real_tau = real_rows["tau"]
    real_tilt = real_rows["tilt_deg"]

    duration_s = float(min(sim_t[-1], vis_t[-1], real_t[-1]))
    n_frames = int(math.floor(duration_s * fps)) + 1

    # Orient initial camera to a front-3/4 view of the operator's starting heading
    init_quat = heading_quat_wxyz(vis_q36[0, 3:7])
    yaw0_deg = math.degrees(yaw_from_quat_wxyz(init_quat))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.8
    cam.azimuth = (yaw0_deg + 150.0) % 360.0
    cam.elevation = -15.0

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (3 * width, height))

    last_valid_q36 = vis_q36[0].copy()
    # Keep track of last valid index per frame monotonically
    last_vis_k = -1

    try:
        for fi in range(n_frames):
            t_rel = fi / float(fps)

            # 1) Kinematic Reference (latest published vision frame <= t_rel)
            vk = int(np.searchsorted(vis_t, t_rel + 1e-9, side="right") - 1)
            vk = min(max(vk, 0), len(vis_t) - 1)
            for kk in range(last_vis_k + 1, vk + 1):
                if vis_valid[kk]:
                    last_valid_q36 = vis_q36[kk].copy()
            last_vis_k = max(last_vis_k, vk)
            q36_now = vis_q36[vk] if vis_valid[vk] else last_valid_q36

            data_ref.qpos[:] = 0.0
            data_ref.qpos[0:3] = q36_now[0:3]
            data_ref.qpos[3:7] = q36_now[3:7] / np.linalg.norm(q36_now[3:7])
            data_ref.qpos[qadr] = q36_now[7:36][sdk_idx]
            mujoco.mj_kinematics(model, data_ref)

            # 2) SONIC MuJoCo Simulation
            sk = int(np.searchsorted(sim_t, t_rel + 1e-9, side="right") - 1)
            sk = min(max(sk, 0), len(sim_t) - 1)
            data_sim.qpos[:] = 0.0
            data_sim.qpos[0:3] = sim_pos[sk]
            data_sim.qpos[3:7] = sim_quat[sk] / np.linalg.norm(sim_quat[sk])
            data_sim.qpos[qadr] = sim_q29[sk][sdk_idx]
            mujoco.mj_kinematics(model, data_sim)

            # 3) Real G1 measured 29-DoF q (root horizontal fixed, upright at initial yaw, foot-grounded z)
            rk = int(np.searchsorted(real_t, t_rel + 1e-9, side="right") - 1)
            rk = min(max(rk, 0), len(real_t) - 1)
            data_real.qpos[:] = 0.0
            data_real.qpos[0:3] = [0.0, 0.0, 0.757]
            data_real.qpos[3:7] = init_quat
            data_real.qpos[qadr] = real_q[rk][sdk_idx]
            mujoco.mj_kinematics(model, data_real)
            if foot_geoms:
                min_foot_z = min(float(data_real.geom_xpos[g][2]) - FOOT_SPHERE_RADIUS_M for g in foot_geoms)
                data_real.qpos[2] -= min_foot_z
                mujoco.mj_kinematics(model, data_real)

            panels = []
            specs = [
                (
                    data_ref,
                    "1. Kinematic Reference (GMR)",
                    f"t={t_rel:6.2f}s | status={vis_st[vk]}",
                    (255, 255, 255),
                ),
                (
                    data_sim,
                    f"2. SONIC MuJoCo Sim (p{seg['preview_s'] if preview_s is None else preview_s:g})",
                    f"t={t_rel:6.2f}s | tilt={sim_tilt[sk]:4.1f}deg",
                    (180, 255, 180),
                ),
                (
                    data_real,
                    "3. Real G1 Log (q29; root unlogged)",
                    f"t={t_rel:6.2f}s | tilt={real_tilt[rk]:4.1f}deg | tau_max={np.max(np.abs(real_tau[rk])):4.1f}Nm",
                    (180, 220, 255),
                ),
            ]
            for d, title, sub, col in specs:
                cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.6]
                renderer.update_scene(d, camera=cam)
                img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                cv2.rectangle(img, (0, 0), (width, 50), (20, 20, 20), -1)
                cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
                cv2.putText(img, sub, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
                panels.append(img)

            combined = np.hstack(panels)
            writer.write(combined)
            if preview_frame_png is not None and fi == min(n_frames - 1, int(round(12.0 * fps))):
                cv2.imwrite(str(preview_frame_png), combined)
    finally:
        writer.release()
        renderer.close()

    webm_p = None
    gst = shutil.which("gst-launch-1.0")
    if gst and out_mp4.is_file() and out_mp4.stat().st_size > 0:
        webm_p = out_mp4.with_suffix(".webm")
        subprocess.run(
            [
                gst, "-q", "filesrc", f"location={out_mp4}", "!", "decodebin", "!", "videoconvert", "!",
                "video/x-raw,format=I420", "!", "vp8enc", "deadline=1", "cpu-used=8", "threads=8",
                "target-bitrate=4500000", "keyframe-max-dist=60", "!", "webmmux", "!",
                "filesink", f"location={webm_p}",
            ],
            capture_output=True,
            check=False,
            timeout=300,
        )
        if not (webm_p.is_file() and webm_p.stat().st_size > 0):
            webm_p = None
    return webm_p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("outputs/g1_robot/sonic_valid_segments_20261116.json"))
    ap.add_argument("--segment", default="run12_seg2_09")
    ap.add_argument("--preview-s", type=float, default=None)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    seg = _load_segment(a.manifest, a.segment)
    preview_s = float(seg["preview_s"] if a.preview_s is None else a.preview_s)
    out_mp4 = a.out or Path(f"outputs/g1_robot/sonic_triple_{seg['segment_id']}.mp4")

    t0 = time.perf_counter()
    real_rows = _load_real_rows(Path(seg["robot_log"]), int(seg["row_start"]), int(seg["row_end"]))
    vis_slice, sim_out, xml, cfg, spec = _simulate_sonic(seg, preview_s)
    preview_png = out_mp4.with_suffix(".png")
    webm_p = render_triple_video(
        seg,
        vis_slice,
        sim_out,
        real_rows,
        xml,
        cfg,
        spec,
        out_mp4,
        width=a.width,
        height=a.height,
        fps=a.fps,
        preview_frame_png=preview_png,
        preview_s=preview_s,
    )
    summary_p = out_mp4.with_suffix(".json")
    summary_p.write_text(
        json.dumps(
            {
                "segment": seg,
                "preview_s": preview_s,
                "out_mp4": str(out_mp4),
                "out_webm": None if webm_p is None else str(webm_p),
                "preview_png": str(preview_png),
                "sim_summary": sim_out["summary"],
                "render_wall_s": round(time.perf_counter() - t0, 2),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"mp4": str(out_mp4), "webm": None if webm_p is None else str(webm_p), "summary": str(summary_p)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
