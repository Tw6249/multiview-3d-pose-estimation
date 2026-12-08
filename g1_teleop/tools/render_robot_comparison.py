"""Multi-panel comparison video renderer for Unitree G1 and Leju Roban S17. SIMULATION ONLY.

Renders two comparison modes from identical recorded/official inputs without altering physics or clamping metrics:

1. `cross_robot` (2x2 grid, 960x960 @ 25 fps):
   On recorded 4-camera real human walking episodes (`live_frames_walk_20261113`: e.g. `walk_w4`, `walk_w0`, `walk_w2`):
   - Top-Left:     3D Human Skeleton (Golden-27 points in world W, floor grid, mid-hip XY trail).
   - Top-Right:    Leju Roban S17 Kinematic Reference (`KeypointIKRetargeter("retarget_keypoint_ik_roban_s17")`).
   - Bottom-Left:  Unitree G1 Closed-Loop Physics (`GmrRetargeter` -> `G1Controller(SonicPolicy)` -> `TwistPlant`).
   - Bottom-Right: Leju Roban S17 Closed-Loop Physics (`KeypointIKRetargeter` -> `G1Controller(HeftPolicy)` ->
                   500 Hz `RobanPhysicsPlant`).

2. `roban_walk_csv` (1x2 side-by-side, 960x480 @ 25 fps):
   On official LejuLab 50 Hz HEFT walking clip (`heft_roban_s17_walk_csv`, 5.98 s):
   - Left:  Official HEFT CSV kinematic reference on `biped_s17`.
   - Right: Causal `HeftPolicy(preview_s=0.16)` -> 500 Hz MuJoCo `RobanPhysicsPlant`.

Contract
--------
Inputs:
  - `--modes`: comma-separated subset of `cross_robot,roban_walk_csv` (default: both).
  - `--episodes`: comma-separated walking episodes from `walking_benchmark.WALK_JSONL_EPISODES` (default: `walk_w4,walk_w0`).
  - `--stand-prefix-s`: standing hold prefix before motion replay so both controllers pass RAMP + AlignmentGate in
    lockstep (default: `1.5` s).
  - `--g1-policy`: G1 policy name (`sonic`, `twist2`, `twist`; default: `sonic`), `--g1-preview-s` (default: `0.25`).
  - `--roban-preview-s`: HEFT causal preview horizon in seconds (default: `0.16`).
Outputs:
  Under `outputs/g1_teleop/roban_comparison/<run-name>/`:
  - Per clip: `<clip>.mp4`, `<clip>.webm` (when `gst-launch-1.0` is present), `<clip>_keyframes.png` (2x2 contact sheet).
  - `summary.json`: exact unclipped simulation metrics for every rendered clip.
Units & Coordinate Frames:
  World W (+X forward, +Y left, +Z up, floor z = 0); meters, radians, degrees (tilt), seconds.
Time Base:
  Simulated monotonic host seconds `t_s` (500 Hz controller tick, 50 Hz policy tick; video resampled at `--fps`).
Failure Behavior:
  Missing/hash-mismatched assets raise AssetMissing/AssetHashMismatch; unknown episodes raise ValueError; any MuJoCo
  fall or controller DAMPING event is recorded verbatim in `summary.json` and rendered honestly to video.
Verification:
  Visual inspection of `<clip>_keyframes.png` and `g1_teleop/tests/test_isolation.py`,
  `g1_teleop/tests/test_roban_integration.py`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np                                                                       # noqa: E402

from ..assets import OUTPUT_ROOT, asset_path, output_dir                                 # noqa: E402
from ..config import load_config                                                         # noqa: E402
from ..contracts.camera import load_rig_calibration_json                                 # noqa: E402
from ..contracts.conventions import (                                                    # noqa: E402
    heading_quat_wxyz, tilt_rad_from_quat_wxyz, yaw_from_quat_wxyz,
)
from ..contracts.keypoints import KP, TRUNK                                              # noqa: E402
from ..contracts.messages import (                                                       # noqa: E402
    VALID_TRACKING_STATUS, Keypoints2D, RobotReference, Skeleton3D,
)
from ..contracts.robot_spec import RobotSpec, load_robot_spec                            # noqa: E402
from ..eval.metrics import best_lag                                                      # noqa: E402
from ..perception_3d.pipeline import Perception3DPipeline, load_perception_config        # noqa: E402
from ..retargeting.gmr_mhe import GmrMheRetargeter                                       # noqa: E402
from ..retargeting.heft_csv import load_heft_deploy_references                           # noqa: E402
from ..retargeting.keypoint_ik import KeypointIKRetargeter                               # noqa: E402
from ..runtime.vision_process import published_status                                    # noqa: E402
from ..wbc_deploy.controller import G1Controller                                         # noqa: E402
from ..wbc_deploy.policies import load_policy                                            # noqa: E402
from ..wbc_deploy.policies.heft import HeftPolicy                                        # noqa: E402
from ..wbc_deploy.policy_binding import (                                                # noqa: E402
    bind_policy_controller_config, policy_sim_plant_variant,
)
from ..wbc_deploy.roban_sim import RobanPhysicsPlant                                     # noqa: E402
from .roban_closed_loop import MIN_PELVIS_Z_FALL_M, TILT_FALL_DEG                        # noqa: E402
from .run_robot import apply_alignment_overrides                                         # noqa: E402
from .twist_sim_check import TwistPlant, prepare_sim_assets                              # noqa: E402
from .walking_benchmark import (                                                         # noqa: E402
    evaluate_controller_episode, load_episode_skeletons, operator_xy_summary, retarget_episode,
)

# Real 50 Hz Nov 18 4-camera indoor turning windows matching reports/2026-11-22-two-view-leg-mhe-routes.md.
NOV18_TURN_EPISODES: dict[str, dict] = {
    "035713_turn": {"run": "live_20261118_035713", "start": 10900, "stop": 12200},
    "041508_turn": {"run": "live_20261118_041508", "start": 85500, "stop": 86750},
    "045209_turn": {"run": "live_20261118_045209", "start": 36600, "stop": 37400},
}
NOV18_CALIB_REL = Path("calibration") / "calib_20261116b" / "physical_cameras_bin2_812x620.json"

# Golden-27 skeleton bone connections grouped by side for intuitive left/right visual verification (BGR colors).
_SKEL_EDGES_TRUNK: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
)
_SKEL_EDGES_LEFT: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_index_mcp"),
    ("left_wrist", "left_pinky_mcp"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"),
    ("left_ankle", "left_big_toe"),
    ("left_heel", "left_big_toe"),
    ("left_big_toe", "left_small_toe"),
)
_SKEL_EDGES_RIGHT: tuple[tuple[str, str], ...] = (
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_index_mcp"),
    ("right_wrist", "right_pinky_mcp"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"),
    ("right_ankle", "right_big_toe"),
    ("right_heel", "right_big_toe"),
    ("right_big_toe", "right_small_toe"),
)


def _transcode_webm(mp4_path: Path) -> Path | None:
    """Transcode `.mp4` to VP8 `.webm` via `gst-launch-1.0` when available (matches render_sonic_triple.py)."""
    gst = shutil.which("gst-launch-1.0")
    if not (gst and mp4_path.is_file() and mp4_path.stat().st_size > 0):
        return None
    webm_p = mp4_path.with_suffix(".webm")
    subprocess.run(
        [
            gst, "-q", "filesrc", f"location={mp4_path}", "!", "decodebin", "!", "videoconvert", "!",
            "video/x-raw,format=I420", "!", "vp8enc", "deadline=1", "cpu-used=8", "threads=8",
            "target-bitrate=4500000", "keyframe-max-dist=60", "!", "webmmux", "!",
            "filesink", f"location={webm_p}",
        ],
        capture_output=True,
        check=False,
        timeout=300,
    )
    if webm_p.is_file() and webm_p.stat().st_size > 0:
        return webm_p
    return None


def _draw_hud(
    img: np.ndarray,
    title: str,
    subtitle: str,
    title_bgr: tuple[int, int, int],
    *,
    badge: str = "SIMULATION ONLY",
) -> np.ndarray:
    """Draw a clean top HUD bar and bottom-right scope badge onto a BGR panel."""
    import cv2

    h, w = img.shape[:2]
    # Translucent dark banner at top so floor/robot behind top edge stays subtly visible
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), (18, 20, 24), -1)
    cv2.addWeighted(overlay, 0.84, img, 0.16, 0.0, img)
    cv2.line(img, (0, 54), (w, 54), (70, 76, 86), 1)
    cv2.putText(img, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, title_bgr, 1, cv2.LINE_AA)
    cv2.putText(img, subtitle, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 232, 236), 1, cv2.LINE_AA)
    if badge:
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        x0, y0 = w - tw - 14, h - th - 12
        cv2.rectangle(img, (x0 - 4, y0 - 4), (w - 4, h - 4), (18, 20, 24), -1)
        cv2.putText(img, badge, (x0, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 185, 195), 1, cv2.LINE_AA)
    return img


def _project_points_mujoco_cam(
    pts: np.ndarray,
    *,
    lookat: np.ndarray,
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
    width: int,
    height: int,
    fovy_deg: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world W points using MuJoCo's exact mjvCamera convention.

    Returns `(uv, zc)` where `uv` is (N, 2) pixel coordinates and `zc` is depth along optical axis.
    """
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
    cam_pos = np.asarray(lookat, dtype=np.float64) - float(distance) * fwd
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up = np.cross(right, fwd)

    rel = np.asarray(pts, dtype=np.float64) - cam_pos[None, :]
    zc = rel @ fwd
    xc = rel @ right
    yc = rel @ up
    fy = (0.5 * float(height)) / math.tan(0.5 * math.radians(fovy_deg))
    safe_z = np.where(zc > 0.05, zc, np.nan)
    u = 0.5 * float(width) + fy * (xc / safe_z)
    v = 0.5 * float(height) - fy * (yc / safe_z)
    return np.stack([u, v], axis=-1), zc


def _render_human_skeleton_panel(
    skeleton: Skeleton3D,
    trail_xy: np.ndarray,
    *,
    lookat: np.ndarray,
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
    width: int,
    height: int,
    title: str,
    subtitle: str,
    gated: bool = False,
    highlight_2v: bool = True,
) -> np.ndarray:
    """Render a 3D Golden-27 human skeleton on a perspective floor grid matching MuJoCo camera geometry.

    When `gated=True`, the skeleton is tinted red/coral to indicate perception-gated/rejected outlier frames.
    When `highlight_2v=True` (and not gated), bones with an endpoint observed by only 2 views are highlighted yellow.
    """
    import cv2

    img = np.full((height, width, 3), (30, 34, 40), dtype=np.uint8)
    cam_kw = dict(
        lookat=lookat,
        distance=distance,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        width=width,
        height=height,
    )

    # 1) Perspective floor grid (z = 0, 0.5 m step centered around lookat XY)
    cx = round(float(lookat[0]) * 2.0) * 0.5
    cy = round(float(lookat[1]) * 2.0) * 0.5
    span = 3.0
    step = 0.5
    xs = np.arange(cx - span, cx + span + 1e-6, step)
    ys = np.arange(cy - span, cy + span + 1e-6, step)
    grid_segs: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = []
    for x in xs:
        col = (68, 74, 84) if abs(x) < 1e-6 else (50, 55, 64)
        grid_segs.append((np.array([x, ys[0], 0.0]), np.array([x, ys[-1], 0.0]), col))
    for y in ys:
        col = (68, 74, 84) if abs(y) < 1e-6 else (50, 55, 64)
        grid_segs.append((np.array([xs[0], y, 0.0]), np.array([xs[-1], y, 0.0]), col))
    seg_pts = np.asarray([p for a, b, _ in grid_segs for p in (a, b)], dtype=np.float64)
    seg_uv, seg_z = _project_points_mujoco_cam(seg_pts, **cam_kw)
    for i, (_, _, col) in enumerate(grid_segs):
        z0, z1 = seg_z[2 * i], seg_z[2 * i + 1]
        if z0 > 0.1 and z1 > 0.1 and np.all(np.isfinite(seg_uv[2 * i:2 * i + 2])):
            p0 = tuple(np.round(seg_uv[2 * i]).astype(int))
            p1 = tuple(np.round(seg_uv[2 * i + 1]).astype(int))
            cv2.line(img, p0, p1, col, 1, cv2.LINE_AA)

    # 2) Floor mid-hip XY trail (z = 0.01 m; valid frames only)
    if trail_xy.shape[0] >= 2:
        trail_3d = np.column_stack([trail_xy, np.full(trail_xy.shape[0], 0.01, dtype=np.float64)])
        t_uv, t_z = _project_points_mujoco_cam(trail_3d, **cam_kw)
        for k in range(trail_3d.shape[0] - 1):
            if t_z[k] > 0.1 and t_z[k + 1] > 0.1 and np.all(np.isfinite(t_uv[k:k + 2])):
                p0 = tuple(np.round(t_uv[k]).astype(int))
                p1 = tuple(np.round(t_uv[k + 1]).astype(int))
                cv2.line(img, p0, p1, (90, 210, 235), 2, cv2.LINE_AA)

    # 3) Skeleton bones and joints (only valid finite points drawn)
    pts = np.asarray(skeleton.points_m, dtype=np.float64)
    val = np.asarray(skeleton.valid, dtype=bool) & np.all(np.isfinite(pts), axis=1)
    nviews = np.asarray(skeleton.n_views, dtype=np.int64)
    uv, zc = _project_points_mujoco_cam(pts, **cam_kw)

    # Floor shadow projection directly under valid hips for grounding clarity
    if val[KP["left_hip"]] and val[KP["right_hip"]]:
        mid_hip = 0.5 * (pts[KP["left_hip"]] + pts[KP["right_hip"]])
        sh_uv, sh_z = _project_points_mujoco_cam(np.array([[mid_hip[0], mid_hip[1], 0.01]]), **cam_kw)
        if sh_z[0] > 0.1 and np.all(np.isfinite(sh_uv[0])):
            cv2.circle(img, tuple(np.round(sh_uv[0]).astype(int)), 5, (70, 90, 220) if gated else (70, 175, 195), -1, cv2.LINE_AA)

    # Spine midpoint line (mid_hip -> mid_shoulder -> nose)
    if val[KP["left_hip"]] and val[KP["right_hip"]] and val[KP["left_shoulder"]] and val[KP["right_shoulder"]]:
        m_hip = 0.5 * (pts[KP["left_hip"]] + pts[KP["right_hip"]])
        m_sh = 0.5 * (pts[KP["left_shoulder"]] + pts[KP["right_shoulder"]])
        sp_pts = [m_hip, m_sh]
        if val[KP["nose"]]:
            sp_pts.append(pts[KP["nose"]])
        sp_uv, sp_z = _project_points_mujoco_cam(np.asarray(sp_pts), **cam_kw)
        sp_col = (95, 100, 235) if gated else (220, 224, 230)
        for i in range(len(sp_pts) - 1):
            if sp_z[i] > 0.1 and sp_z[i + 1] > 0.1 and np.all(np.isfinite(sp_uv[i:i + 2])):
                cv2.line(
                    img,
                    tuple(np.round(sp_uv[i]).astype(int)),
                    tuple(np.round(sp_uv[i + 1]).astype(int)),
                    sp_col,
                    2,
                    cv2.LINE_AA,
                )

    edge_groups = [
        (_SKEL_EDGES_TRUNK, (230, 232, 236), 2),
        (_SKEL_EDGES_LEFT, (255, 195, 70), 3),   # Cyan-Blue = Left
        (_SKEL_EDGES_RIGHT, (80, 155, 255), 3),  # Orange = Right
    ]
    for edges, base_col, thick in edge_groups:
        for a_name, b_name in edges:
            ia, ib = KP[a_name], KP[b_name]
            if val[ia] and val[ib] and zc[ia] > 0.1 and zc[ib] > 0.1 and np.all(np.isfinite(uv[[ia, ib]])):
                if gated:
                    col = (90, 95, 240)
                elif highlight_2v and (nviews[ia] == 2 or nviews[ib] == 2):
                    col = (55, 240, 255)  # Vivid yellow highlights 2-view occluded limbs
                else:
                    col = base_col
                cv2.line(
                    img,
                    tuple(np.round(uv[ia]).astype(int)),
                    tuple(np.round(uv[ib]).astype(int)),
                    col,
                    thick,
                    cv2.LINE_AA,
                )

    for idx in range(pts.shape[0]):
        if not (val[idx] and zc[idx] > 0.1 and np.all(np.isfinite(uv[idx]))):
            continue
        p = tuple(np.round(uv[idx]).astype(int))
        if gated:
            col = (110, 115, 250)
        elif highlight_2v and nviews[idx] == 2:
            col = (70, 245, 255)
        elif idx in (KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"], KP["left_hip"], KP["left_knee"],
                     KP["left_ankle"], KP["left_heel"], KP["left_big_toe"], KP["left_small_toe"],
                     KP["left_index_mcp"], KP["left_pinky_mcp"]):
            col = (255, 220, 120)
        elif idx in (KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"], KP["right_hip"], KP["right_knee"],
                     KP["right_ankle"], KP["right_heel"], KP["right_big_toe"], KP["right_small_toe"],
                     KP["right_index_mcp"], KP["right_pinky_mcp"]):
            col = (120, 185, 255)
        else:
            col = (245, 245, 245)
        cv2.circle(img, p, 4, col, -1, cv2.LINE_AA)

    # Bottom-left legend
    leg_w = 266 if highlight_2v else 178
    cv2.rectangle(img, (6, height - 26), (leg_w, height - 6), (18, 20, 24), -1)
    cv2.putText(img, "L=cyan", (12, height - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 205, 90), 1, cv2.LINE_AA)
    cv2.putText(img, "R=orange", (78, height - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (90, 165, 255), 1, cv2.LINE_AA)
    if highlight_2v:
        if gated:
            cv2.putText(img, "GATED", (166, height - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (95, 100, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "2v=yellow", (166, height - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (60, 240, 255), 1, cv2.LINE_AA)

    title_col = (115, 125, 255) if gated else (140, 235, 255)
    return _draw_hud(img, title, subtitle, title_col, badge="GATED FRAME" if gated else "4-CAM VISION")


def _save_contact_sheet(frames: list[tuple[float, np.ndarray]], out_png: Path) -> None:
    """Save a 2x2 keyframe contact sheet with dedicated header strips (never occluding panel HUDs)."""
    import cv2

    if not frames:
        return
    selected = list(frames[:4])
    while len(selected) < 4:
        selected.append(selected[-1])
    tiles = []
    hdr_h = 28
    for t_s, frame in selected:
        fh, fw = frame.shape[:2]
        scale = min(1.0, 640.0 / max(fw, fh))
        tw, th = int(round(fw * scale)), int(round(fh * scale))
        body = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        header = np.full((hdr_h, tw, 3), (14, 16, 20), dtype=np.uint8)
        cv2.putText(header, f"Keyframe  t = {t_s:5.2f} s", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 245, 160), 1, cv2.LINE_AA)
        cv2.line(header, (0, hdr_h - 1), (tw, hdr_h - 1), (75, 82, 94), 1)
        tile = np.vstack([header, body])
        cv2.rectangle(tile, (0, 0), (tw - 1, tile.shape[0] - 1), (90, 98, 110), 2)
        tiles.append(tile)
    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top, bot])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)


def _retarget_roban_episode(skeletons: list[Skeleton3D]) -> dict:
    """Causal per-frame KeypointIKRetargeter(roban_s17) pass matching walking_benchmark.retarget_episode."""
    rt = KeypointIKRetargeter("retarget_keypoint_ik_roban_s17")
    rt.reset()
    refs: list[RobotReference] = []
    for sk in skeletons:
        r = rt.step(sk)
        r.validate(n_joints=21)
        refs.append(r)
    q = np.asarray([r.to_q() for r in refs], dtype=np.float64)
    dq = np.asarray([r.to_dq() for r in refs], dtype=np.float64)
    st = np.asarray([r.status for r in refs])
    t = np.asarray([float(r.t_capture_s) for r in refs], dtype=np.float64)
    valid = np.isin(st, VALID_TRACKING_STATUS) & np.all(np.isfinite(q), axis=1) & np.all(np.isfinite(dq), axis=1)
    return {"references": refs, "t": t, "q": q, "dq": dq, "valid": valid, "status": st}


def _evaluate_roban_controller_episode(
    stream: dict,
    *,
    preview_s: float = 0.16,
    stand_prefix_s: float = 1.5,
    ramp_mode: str = "handoff",
    no_alignment: bool = False,
    engage_after_s: float = 0.0,
) -> tuple[dict, dict, RobanPhysicsPlant]:
    """Full end-to-end G1Controller(HeftPolicy, stage='ground') + 500 Hz RobanPhysicsPlant closed-loop simulation.

    Mirrors `walking_benchmark.evaluate_controller_episode` on identical `stand_prefix_s` and `bus_reference_at(t_s)`
    scheduling so G1 and Roban S17 align frame-for-frame.
    """
    if ramp_mode not in ("handoff", "open_loop"):
        raise ValueError(f"ramp_mode must be 'handoff' or 'open_loop', got {ramp_mode!r}")

    refs_raw: list[RobotReference] = stream["references"]
    t_cap: np.ndarray = stream["t"]
    if not stream["valid"].any():
        raise ValueError("No valid tracking frames in Roban retargeted stream")
    k0 = int(np.flatnonzero(stream["valid"])[0])
    q0 = refs_raw[k0]

    policy = HeftPolicy(preview_s=preview_s)
    spec: RobotSpec = load_robot_spec("robot_roban_s17_21dof")
    ctrl_cfg = copy.deepcopy(load_config("wbc_controller_roban_s17"))
    if ramp_mode == "handoff":
        ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.2
        ctrl_cfg["startup"]["gain_ramp_s"] = 0.0
        ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = 0.0
    if no_alignment:
        ctrl_cfg = apply_alignment_overrides(ctrl_cfg, no_alignment=True)

    plant = RobanPhysicsPlant(cfg=policy.config, spec=spec)
    init_z = float(policy.config["sim"]["initial_root_pos_m"][2])
    plant.reset(
        root_pos=[0.0, 0.0, init_z],
        root_quat_wxyz=heading_quat_wxyz(q0.root_quat_wxyz),
        q_joints=spec.default_stance.copy(),
    )
    policy.reset()
    controller = G1Controller(policy, stage="ground", control="policy", cfg=ctrl_cfg, spec=spec, t_start_s=0.0)

    cmd_dt = 1.0 / float(ctrl_cfg["rates"]["command_hz"])  # 0.002 s (500 Hz)
    pol_every = int(round(float(ctrl_cfg["rates"]["command_hz"]) / float(ctrl_cfg["rates"]["policy_hz"])))  # 10 (50 Hz)
    substeps = max(1, int(round(cmd_dt / plant.dt)))  # 1 substep at 500 Hz

    t0_cap = float(t_cap[0])
    stream_dur_s = float(t_cap[-1] - t0_cap) + float(stand_prefix_s)
    n_cmd_steps = int(math.ceil(stream_dur_s / cmd_dt))

    engaged_requested = False
    phase_times: dict[str, float | None] = {
        "stance_entered_s": None, "alignment_passed_s": None, "clutch_entered_s": None, "track_entered_s": None,
    }
    fall_s: float | None = None
    fall_reason: str | None = None

    pol_t: list[float] = []
    pol_phase: list[str] = []
    pol_fb: list[str] = []
    pelvis_xyz: list[np.ndarray] = []
    pelvis_quat: list[np.ndarray] = []
    q21_phys: list[np.ndarray] = []
    ref_xyz: list[np.ndarray] = []
    ref_quat: list[np.ndarray] = []
    ref_q21: list[np.ndarray] = []
    tilts_deg: list[float] = []

    def bus_reference_at(t_s: float) -> tuple[RobotReference, int]:
        if stand_prefix_s > 0.0 and (t_cap[k0] - t0_cap) <= t_s < (t_cap[k0] - t0_cap) + stand_prefix_s:
            idx = k0
            t_pub = t_s
        else:
            eff = t_s - (stand_prefix_s if t_s >= (t_cap[k0] - t0_cap) + stand_prefix_s else 0.0)
            idx = int(np.searchsorted(t_cap, t0_cap + eff + 1e-9, side="right") - 1)
            idx = min(max(idx, 0), len(refs_raw) - 1)
            t_pub = float(t_cap[idx] - t0_cap) + (stand_prefix_s if (stand_prefix_s > 0.0 and idx >= k0) else 0.0)
        r = refs_raw[idx]
        return (
            RobotReference(
                seq=int(r.seq),
                t_capture_s=float(r.t_capture_s),
                t_host_publish_s=min(float(t_s), float(t_pub)),
                root_pos_m=r.root_pos_m.copy(),
                root_quat_wxyz=r.root_quat_wxyz.copy(),
                joint_pos_rad=r.joint_pos_rad.copy(),
                root_lin_vel_m_s=r.root_lin_vel_m_s.copy(),
                root_ang_vel_rad_s=r.root_ang_vel_rad_s.copy(),
                joint_vel_rad_s=r.joint_vel_rad_s.copy(),
                status=r.status,
                source=r.source,
            ),
            idx,
        )

    for step_idx in range(n_cmd_steps):
        t_s = (step_idx + 1) * cmd_dt
        state = plant.read_state(t_s)
        if step_idx % pol_every == 0:
            bus_ref, _ = bus_reference_at(t_s)
            pdiag = controller.policy_tick(state, bus_ref, t_s)
            if (controller.phase == "STANCE" and controller.alignment_status.passed
                    and not engaged_requested and t_s >= engage_after_s):
                if phase_times["alignment_passed_s"] is None:
                    phase_times["alignment_passed_s"] = round(t_s, 3)
                controller.request_engage()
                engaged_requested = True
            p_pos, p_quat = plant.root_pose()
            tilt_d = math.degrees(tilt_rad_from_quat_wxyz(p_quat))
            cref = pdiag.get("reference")
            pol_t.append(t_s)
            pol_phase.append(controller.phase)
            pol_fb.append(str(pdiag.get("fallback", "")))
            pelvis_xyz.append(p_pos.copy())
            pelvis_quat.append(p_quat.copy())
            q21_phys.append(state.q.copy())
            tilts_deg.append(tilt_d)
            if cref is not None:
                ref_xyz.append(cref.root_pos_m.copy())
                ref_quat.append(cref.root_quat_wxyz.copy())
                ref_q21.append(cref.joint_pos_rad.copy())
            else:
                ref_xyz.append(bus_ref.root_pos_m.copy())
                ref_quat.append(bus_ref.root_quat_wxyz.copy())
                ref_q21.append(bus_ref.joint_pos_rad.copy())

        cmd = controller.command_tick(state, t_s)
        ph = controller.phase
        if ph == "STANCE" and phase_times["stance_entered_s"] is None:
            phase_times["stance_entered_s"] = round(t_s, 3)
        elif ph == "CLUTCH" and phase_times["clutch_entered_s"] is None:
            phase_times["clutch_entered_s"] = round(t_s, 3)
        elif ph == "TRACK" and phase_times["track_entered_s"] is None:
            phase_times["track_entered_s"] = round(t_s, 3)

        if cmd is not None:
            plant.step_command(cmd, n_substeps=substeps)
        p_pos, p_quat = plant.root_pose()
        tilt_d = math.degrees(tilt_rad_from_quat_wxyz(p_quat))
        non_foot = plant.non_foot_floor_contact()
        if fall_s is None and (non_foot or tilt_d >= TILT_FALL_DEG or float(p_pos[2]) < MIN_PELVIS_Z_FALL_M):
            fall_s = round(t_s, 3)
            fall_reason = "tilt" if tilt_d >= TILT_FALL_DEG else ("pelvis_low" if float(p_pos[2]) < MIN_PELVIS_Z_FALL_M else "non_foot_contact")
        if fall_s is not None and t_s - fall_s >= 0.5:
            break

    phases_arr = np.asarray(pol_phase)
    fb_arr = np.asarray(pol_fb)
    m_trk = phases_arr == "TRACK"
    m_eval = np.isin(phases_arr, ("CLUTCH", "TRACK"))
    p_arr = np.asarray(pelvis_xyz)
    r_arr = np.asarray(ref_xyz)
    q_phys = np.asarray(q21_phys)
    q_ref = np.asarray(ref_q21)
    t_arr = np.asarray(tilts_deg)

    if m_eval.sum() >= 2:
        phys_path = float(np.sum(np.linalg.norm(np.diff(p_arr[m_eval, :2], axis=0), axis=1)))
        phys_net = float(np.linalg.norm(p_arr[m_eval][-1, :2] - p_arr[m_eval][0, :2]))
        ref_path = float(np.sum(np.linalg.norm(np.diff(r_arr[m_eval, :2], axis=0), axis=1)))
        ref_net = float(np.linalg.norm(r_arr[m_eval][-1, :2] - r_arr[m_eval][0, :2]))
    else:
        phys_path = phys_net = ref_path = ref_net = 0.0

    lk_i, rk_i = spec.index("leg_l4_joint"), spec.index("leg_r4_joint")
    if m_eval.sum() >= 5:
        knee_rom = float(0.5 * ((np.percentile(q_phys[m_eval, lk_i], 95) - np.percentile(q_phys[m_eval, lk_i], 5)) +
                                (np.percentile(q_phys[m_eval, rk_i], 95) - np.percentile(q_phys[m_eval, rk_i], 5))))
        lag_s, rmse_best = best_lag(q_ref[m_eval], q_phys[m_eval], 50.0, max_lag_s=0.66)
        lag_ms = round(1e3 * float(lag_s), 1)
        rmse_rad = round(float(rmse_best), 3)
    else:
        knee_rom, lag_ms, rmse_rad = 0.0, math.nan, math.nan

    survived_primary = fall_s is None
    clean_controller = controller.damping_reason is None and phase_times["track_entered_s"] is not None
    summary = {
        "mode": "controller",
        "robot": "roban_s17",
        "policy": policy.name,
        "preview_s": preview_s,
        "completed": bool(survived_primary and clean_controller),
        "survived_primary": survived_primary,
        "fall_s": fall_s,
        "fall_reason": fall_reason,
        "final_phase": controller.phase,
        "damping_reason": controller.damping_reason,
        "phase_times_s": phase_times,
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
        "min_pelvis_z_m": round(float(np.min(p_arr[:, 2])), 4) if p_arr.size else math.nan,
    }
    traces = {
        "t": np.asarray(pol_t, dtype=np.float64),
        "phase": phases_arr,
        "fallback": fb_arr,
        "pelvis_pos": p_arr,
        "pelvis_quat": np.asarray(pelvis_quat, dtype=np.float64),
        "q21": q_phys,
        "ref_root_pos": r_arr,
        "ref_root_quat": np.asarray(ref_quat, dtype=np.float64),
        "ref_q21": q_ref,
        "tilt_deg": t_arr,
    }
    return summary, traces, plant


def _slice_stream(stream: dict, k_start: int) -> dict:
    out = {}
    for k, v in stream.items():
        if isinstance(v, np.ndarray) and v.shape[0] > k_start:
            out[k] = v[k_start:]
        elif isinstance(v, list) and len(v) > k_start:
            out[k] = v[k_start:]
        else:
            out[k] = v
    return out


def render_cross_robot_episode(
    episode: str,
    out_dir: Path,
    *,
    g1_policy_name: str = "sonic",
    g1_preview_s: float = 0.25,
    roban_preview_s: float = 0.16,
    stand_prefix_s: float = 1.5,
    panel_size: int = 480,
    fps: int = 25,
) -> dict:
    """Run G1 (GMR+SONIC) and Roban S17 (KeypointIK+HEFT) on the same real walking episode and render 2x2 video."""
    import cv2
    import mujoco
    from ..retargeting.gmr_backend import load_effective_config
    from ..retargeting.robot_model import load_kinematic_model

    t_wall0 = time.perf_counter()
    skeletons = load_episode_skeletons(episode)
    op_xy = operator_xy_summary(skeletons)

    # 1) Retarget causally from frame 0 for BOTH robots independently
    g1_spec = load_robot_spec("robot_g1_29dof")
    gmr_cfg = copy.deepcopy(load_config("retarget_gmr"))
    eff_gmr = load_effective_config(gmr_cfg)
    g1_kin_model = load_kinematic_model(eff_gmr["shared"]["robot"], g1_spec)
    g1_stream_full = retarget_episode(skeletons, gmr_cfg, model=g1_kin_model, spec=g1_spec)
    roban_stream_full = _retarget_roban_episode(skeletons)

    if not g1_stream_full["valid"].any() or not roban_stream_full["valid"].any():
        raise ValueError(f"Episode {episode!r} lacks tracked frames in G1 or Roban retargeting")

    k0_g1 = int(np.flatnonzero(g1_stream_full["valid"])[0])
    k0_rb = int(np.flatnonzero(roban_stream_full["valid"])[0])
    k_start = max(k0_g1, k0_rb)

    skel_sub = skeletons[k_start:]
    g1_stream = _slice_stream(g1_stream_full, k_start)
    roban_stream = _slice_stream(roban_stream_full, k_start)
    t_cap = g1_stream["t"]
    t0_cap = float(t_cap[0])

    # 2) Unitree G1 closed-loop simulation (exact walking_benchmark mainline)
    g1_policy, g1_pol_cfg, _ = load_policy(g1_policy_name, sim=True, preview_s=g1_preview_s)
    g1_plant_variant = policy_sim_plant_variant(g1_policy)
    g1_ctrl_cfg = bind_policy_controller_config(load_config("wbc_controller"), g1_policy, spec=g1_spec)
    g1_xml, _ = prepare_sim_assets(g1_pol_cfg)
    g1_traces: dict = {}
    g1_summary = evaluate_controller_episode(
        g1_stream,
        ctrl_cfg=g1_ctrl_cfg,
        twist_cfg=g1_pol_cfg,
        spec=g1_spec,
        xml=g1_xml,
        policy=g1_policy,
        plant_variant=g1_plant_variant,
        stand_prefix_s=stand_prefix_s,
        ramp_mode="handoff",
        traces_out=g1_traces,
    )

    # 3) Leju Roban S17 closed-loop simulation (same stand_prefix_s and aligned initial heading)
    roban_summary, roban_traces, roban_plant = _evaluate_roban_controller_episode(
        roban_stream,
        preview_s=roban_preview_s,
        stand_prefix_s=stand_prefix_s,
        ramp_mode="handoff",
    )

    # 4) Set up headless MuJoCo renderers for G1 and Roban S17
    g1_model = mujoco.MjModel.from_xml_path(str(g1_xml))
    g1_data = mujoco.MjData(g1_model)
    g1_render = mujoco.Renderer(g1_model, panel_size, panel_size)
    g1_plant_ref = TwistPlant(g1_xml, g1_pol_cfg, g1_spec, variant=g1_plant_variant)

    rb_model = roban_plant.model
    rb_data_ref = mujoco.MjData(rb_model)
    rb_data_sim = mujoco.MjData(rb_model)
    rb_render = mujoco.Renderer(rb_model, panel_size, panel_size)

    # Shared front-3/4 viewing azimuth aligned to initial human/robot heading
    init_quat = heading_quat_wxyz(roban_stream["references"][0].root_quat_wxyz)
    yaw0_deg = math.degrees(yaw_from_quat_wxyz(init_quat))
    cam_az = (yaw0_deg + 145.0) % 360.0
    cam_el = -16.0

    cam_g1 = mujoco.MjvCamera()
    cam_g1.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_g1.distance = 2.75
    cam_g1.azimuth = cam_az
    cam_g1.elevation = cam_el

    cam_rb = mujoco.MjvCamera()
    cam_rb.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_rb.distance = 2.60
    cam_rb.azimuth = cam_az
    cam_rb.elevation = cam_el

    g1_t = np.asarray(g1_traces["t"], dtype=np.float64)
    rb_t = np.asarray(roban_traces["t"], dtype=np.float64)
    duration_s = float(min(g1_t[-1], rb_t[-1]))
    n_frames = int(math.floor(duration_s * fps)) + 1

    # Precompute valid human mid-hip positions for smooth lookat + trail
    tr_idx = [KP[n] for n in TRUNK]
    hip_xyz_all = np.zeros((len(skel_sub), 3), dtype=np.float64)
    last_hip = np.array([0.0, 0.0, 0.9], dtype=np.float64)
    for i, sk in enumerate(skel_sub):
        if np.all(sk.valid[tr_idx]) and np.all(np.isfinite(sk.points_m[tr_idx])):
            last_hip = 0.5 * (sk.points_m[KP["left_hip"]] + sk.points_m[KP["right_hip"]])
        hip_xyz_all[i] = last_hip

    # Keyframe timestamps (20%, 45%, 70%, 90% of active walking span after stand_prefix_s)
    walk_span = max(0.5, duration_s - stand_prefix_s)
    kf_times = [stand_prefix_s + frac * walk_span for frac in (0.18, 0.44, 0.70, 0.92)]
    kf_indices = {min(n_frames - 1, max(0, int(round(ts * fps)))) for ts in kf_times}
    kf_frames: list[tuple[float, np.ndarray]] = []

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"cross_robot_{episode}"
    out_mp4 = out_dir / f"{stem}.mp4"
    out_png = out_dir / f"{stem}_keyframes.png"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * panel_size, 2 * panel_size))

    g1_p0 = np.asarray(g1_traces["pelvis_pos"][0, :2], dtype=np.float64)
    rb_p0 = np.asarray(roban_traces["pelvis_pos"][0, :2], dtype=np.float64)
    rb_ref0 = np.asarray(roban_stream["references"][0].root_pos_m[:2], dtype=np.float64)
    hip_trail: list[np.ndarray] = []
    hip_path = 0.0
    prev_hip_xy: np.ndarray | None = None

    try:
        for fi in range(n_frames):
            t_s = fi / float(fps)
            # Human / Roban Ref stream index synchronized with stand_prefix_s
            if t_s < stand_prefix_s:
                hk = 0
            else:
                hk = int(np.searchsorted(t_cap, t0_cap + (t_s - stand_prefix_s) + 1e-9, side="right") - 1)
                hk = min(max(hk, 0), len(skel_sub) - 1)

            hip_now = hip_xyz_all[hk]
            r_ref = roban_stream["references"][hk]
            sk_now = skel_sub[hk]
            is_gated = (r_ref.status != "tracking") or (int(np.min(sk_now.n_views[tr_idx])) < 3)
            if not is_gated:
                if prev_hip_xy is not None:
                    hip_path += float(np.linalg.norm(hip_now[:2] - prev_hip_xy))
                prev_hip_xy = hip_now[:2].copy()
                hip_trail.append(hip_now[:2].copy())
            look_hip = hip_trail[-1] if hip_trail else hip_now[:2]
            hip_net = float(np.linalg.norm(look_hip - hip_xyz_all[0, :2]))

            # Panel 1 (Top-Left): 3D Human Skeleton
            p_human = _render_human_skeleton_panel(
                sk_now,
                np.asarray(hip_trail, dtype=np.float64) if hip_trail else np.zeros((0, 2)),
                lookat=np.array([look_hip[0], look_hip[1], 0.88]),
                distance=3.15,
                azimuth_deg=cam_az,
                elevation_deg=cam_el,
                width=panel_size,
                height=panel_size,
                title=f"1. Human 3D Skeleton ({episode})",
                subtitle=f"t={t_s:5.2f}s | net={hip_net:4.2f}m path={hip_path:4.2f}m | {'GATED' if is_gated else sk_now.tracking_state}",
                gated=is_gated,
                highlight_2v=True,
            )

            # Panel 2 (Top-Right): Roban S17 Kinematic Reference (KeypointIK)
            rb_data_ref.qpos[:] = rb_model.qpos0
            rb_data_ref.qpos[0:3] = r_ref.root_pos_m
            rb_data_ref.qpos[3:7] = r_ref.root_quat_wxyz / np.linalg.norm(r_ref.root_quat_wxyz)
            rb_data_ref.qpos[roban_plant.qadr] = r_ref.joint_pos_rad
            mujoco.mj_kinematics(rb_model, rb_data_ref)
            cam_rb.lookat[:] = [r_ref.root_pos_m[0], r_ref.root_pos_m[1], 0.64]
            rb_render.update_scene(rb_data_ref, camera=cam_rb)
            p_rb_ref = cv2.cvtColor(rb_render.render(), cv2.COLOR_RGB2BGR)
            ref_net_now = float(np.linalg.norm(r_ref.root_pos_m[:2] - rb_ref0))
            _draw_hud(
                p_rb_ref,
                "2. Roban S17 Kinematic Ref (KeypointIK 21-DoF)",
                f"t={t_s:5.2f}s | {r_ref.status} | XY={ref_net_now:4.2f}m z={r_ref.root_pos_m[2]:4.2f}m",
                (255, 225, 145),
                badge="KINEMATIC REF",
            )

            # Panel 3 (Bottom-Left): Unitree G1 Closed-Loop Physics
            gk = min(max(int(np.searchsorted(g1_t, t_s + 1e-9, side="right") - 1), 0), len(g1_t) - 1)
            g1_pos = g1_traces["pelvis_pos"][gk]
            g1_quat = g1_traces["pelvis_quat"][gk]
            g1_q29 = g1_traces["q29"][gk]
            g1_data.qpos[:] = 0.0
            g1_data.qpos[0:3] = g1_pos
            g1_data.qpos[3:7] = g1_quat / np.linalg.norm(g1_quat)
            g1_data.qpos[g1_plant_ref.qadr] = g1_q29[g1_plant_ref.sdk_idx]
            mujoco.mj_kinematics(g1_model, g1_data)
            cam_g1.lookat[:] = [g1_pos[0], g1_pos[1], 0.72]
            g1_render.update_scene(g1_data, camera=cam_g1)
            p_g1 = cv2.cvtColor(g1_render.render(), cv2.COLOR_RGB2BGR)
            g1_net_now = float(np.linalg.norm(g1_pos[:2] - g1_p0))
            _draw_hud(
                p_g1,
                f"3. Unitree G1 Sim (GMR + {g1_policy_name.upper()} 29-DoF)",
                f"t={t_s:5.2f}s | {g1_traces['phase'][gk]} | tilt={g1_traces['tilt_deg'][gk]:4.1f}deg | XY={g1_net_now:4.2f}m",
                (170, 255, 175),
                badge="SIMULATION ONLY",
            )

            # Panel 4 (Bottom-Right): Leju Roban S17 Closed-Loop Physics
            rk = min(max(int(np.searchsorted(rb_t, t_s + 1e-9, side="right") - 1), 0), len(rb_t) - 1)
            rb_pos = roban_traces["pelvis_pos"][rk]
            rb_quat = roban_traces["pelvis_quat"][rk]
            rb_q21 = roban_traces["q21"][rk]
            rb_data_sim.qpos[:] = rb_model.qpos0
            rb_data_sim.qpos[0:3] = rb_pos
            rb_data_sim.qpos[3:7] = rb_quat / np.linalg.norm(rb_quat)
            rb_data_sim.qpos[roban_plant.qadr] = rb_q21
            mujoco.mj_kinematics(rb_model, rb_data_sim)
            cam_rb.lookat[:] = [rb_pos[0], rb_pos[1], 0.64]
            rb_render.update_scene(rb_data_sim, camera=cam_rb)
            p_rb = cv2.cvtColor(rb_render.render(), cv2.COLOR_RGB2BGR)
            rb_net_now = float(np.linalg.norm(rb_pos[:2] - rb_p0))
            _draw_hud(
                p_rb,
                "4. Leju Roban S17 Sim (IK + HEFT 21-DoF)",
                f"t={t_s:5.2f}s | {roban_traces['phase'][rk]} | tilt={roban_traces['tilt_deg'][rk]:4.1f}deg | XY={rb_net_now:4.2f}m",
                (180, 225, 255),
                badge="SIMULATION ONLY",
            )

            top = np.hstack([p_human, p_rb_ref])
            bot = np.hstack([p_g1, p_rb])
            grid = np.vstack([top, bot])
            # Clean 2px divider lines between quadrants
            cv2.line(grid, (panel_size, 0), (panel_size, 2 * panel_size), (85, 92, 102), 2)
            cv2.line(grid, (0, panel_size), (2 * panel_size, panel_size), (85, 92, 102), 2)
            writer.write(grid)
            if fi in kf_indices:
                kf_frames.append((t_s, grid.copy()))
    finally:
        writer.release()
        g1_render.close()
        rb_render.close()

    _save_contact_sheet(kf_frames, out_png)
    out_webm = _transcode_webm(out_mp4)
    return {
        "clip": stem,
        "episode": episode,
        "duration_s": round(duration_s, 3),
        "stand_prefix_s": stand_prefix_s,
        "k_start": k_start,
        "operator_xy": op_xy,
        "g1_summary": g1_summary,
        "roban_summary": roban_summary,
        "files": {
            "mp4": str(out_mp4),
            "webm": None if out_webm is None else str(out_webm),
            "keyframes_png": str(out_png),
        },
        "render_wall_s": round(time.perf_counter() - t_wall0, 2),
    }


def render_roban_walk_csv(
    out_dir: Path,
    *,
    preview_s: float = 0.16,
    settle_steps: int = 25,
    panel_size: int = 480,
    fps: int = 25,
) -> dict:
    """Render side-by-side comparison of Official 50 Hz HEFT Walk CSV vs Roban S17 Closed-Loop Physics."""
    import cv2
    import mujoco

    t_wall0 = time.perf_counter()
    policy = HeftPolicy(preview_s=preview_s)
    plant = RobanPhysicsPlant(cfg=policy.config, spec=policy.spec)
    refs = load_heft_deploy_references(asset_path("heft_roban_s17_walk_csv", verify=True), dt_s=policy.control_dt_s)
    substeps = max(1, int(round(policy.control_dt_s / plant.dt)))

    # Align plant initial heading to refs[0] heading so both panels face the exact same direction on screen
    init_heading = heading_quat_wxyz(refs[0].root_quat_wxyz)
    policy.reset()
    plant.reset(
        root_pos=[float(refs[0].root_pos_m[0]), float(refs[0].root_pos_m[1]), float(refs[0].root_pos_m[2])],
        root_quat_wxyz=init_heading,
        q_joints=refs[0].joint_pos_rad,
    )
    p0 = plant.root_pose()[0].copy()

    schedule = [refs[0]] * int(settle_steps) + refs
    sim_t, sim_pos, sim_quat, sim_q21, sim_tilt = [], [], [], [], []
    ref_pos, ref_quat, ref_q21 = [], [], []
    errs = []
    fall_reason = None
    fall_s = None

    for k, ref in enumerate(schedule):
        t_s = k * policy.control_dt_s
        st = plant.read_state(t_s)
        q_des = policy.step(st, ref)
        plant.step_pd(q_des, policy.kp, policy.kd, n_substeps=substeps)
        pos, quat = plant.root_pose()
        td = math.degrees(tilt_rad_from_quat_wxyz(quat))
        q_now = plant.read_state(t_s).q
        if k >= settle_steps:
            t_rel = (k - settle_steps) * policy.control_dt_s
            sim_t.append(t_rel)
            sim_pos.append(pos.copy())
            sim_quat.append(quat.copy())
            sim_q21.append(q_now.copy())
            sim_tilt.append(td)
            ref_pos.append(ref.root_pos_m.copy())
            ref_quat.append(ref.root_quat_wxyz.copy())
            ref_q21.append(ref.joint_pos_rad.copy())
            errs.append(q_now - ref.joint_pos_rad)
        if fall_reason is None and (td >= TILT_FALL_DEG or float(pos[2]) < MIN_PELVIS_Z_FALL_M or plant.non_foot_floor_contact()):
            fall_reason = "tilt" if td >= TILT_FALL_DEG else ("pelvis_low" if float(pos[2]) < MIN_PELVIS_Z_FALL_M else "non_foot_contact")
            fall_s = round(t_s, 3)

    t_arr = np.asarray(sim_t, dtype=np.float64)
    p_arr = np.asarray(sim_pos, dtype=np.float64)
    q_arr = np.asarray(sim_quat, dtype=np.float64)
    j_arr = np.asarray(sim_q21, dtype=np.float64)
    tilt_arr = np.asarray(sim_tilt, dtype=np.float64)
    rp_arr = np.asarray(ref_pos, dtype=np.float64)
    rq_arr = np.asarray(ref_quat, dtype=np.float64)
    rj_arr = np.asarray(ref_q21, dtype=np.float64)
    err_arr = np.asarray(errs, dtype=np.float64)
    rmse_all = float(np.sqrt(np.mean(np.square(err_arr))))

    model = plant.model
    d_ref = mujoco.MjData(model)
    d_sim = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, panel_size, panel_size)

    yaw0_deg = math.degrees(yaw_from_quat_wxyz(init_heading))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.60
    cam.azimuth = (yaw0_deg + 145.0) % 360.0
    cam.elevation = -16.0

    duration_s = float(t_arr[-1])
    n_frames = int(math.floor(duration_s * fps)) + 1
    kf_indices = {min(n_frames - 1, max(0, int(round(frac * duration_s * fps)))) for frac in (0.15, 0.40, 0.68, 0.95)}
    kf_frames: list[tuple[float, np.ndarray]] = []

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "roban_walk_csv_ref_vs_sim"
    out_mp4 = out_dir / f"{stem}.mp4"
    out_png = out_dir / f"{stem}_keyframes.png"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * panel_size, panel_size))

    try:
        for fi in range(n_frames):
            t_rel = fi / float(fps)
            k = min(max(int(np.searchsorted(t_arr, t_rel + 1e-9, side="right") - 1), 0), len(t_arr) - 1)

            d_ref.qpos[:] = model.qpos0
            d_ref.qpos[0:3] = rp_arr[k]
            d_ref.qpos[3:7] = rq_arr[k] / np.linalg.norm(rq_arr[k])
            d_ref.qpos[plant.qadr] = rj_arr[k]
            mujoco.mj_kinematics(model, d_ref)
            cam.lookat[:] = [rp_arr[k, 0], rp_arr[k, 1], 0.64]
            renderer.update_scene(d_ref, camera=cam)
            left = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            ref_disp = float(np.linalg.norm(rp_arr[k, :2] - rp_arr[0, :2]))
            ref_xy_txt = f"XY={ref_disp:4.2f}m" if ref_disp > 1e-3 else "root XY=0 (CSV in-place)"
            _draw_hud(
                left,
                "1. Official HEFT Walk CSV Ref (50 Hz)",
                f"t={t_rel:5.2f}s | {ref_xy_txt} | z={rp_arr[k, 2]:4.2f}m",
                (255, 225, 145),
                badge="KINEMATIC REF",
            )

            d_sim.qpos[:] = model.qpos0
            d_sim.qpos[0:3] = p_arr[k]
            d_sim.qpos[3:7] = q_arr[k] / np.linalg.norm(q_arr[k])
            d_sim.qpos[plant.qadr] = j_arr[k]
            mujoco.mj_kinematics(model, d_sim)
            cam.lookat[:] = [p_arr[k, 0], p_arr[k, 1], 0.64]
            renderer.update_scene(d_sim, camera=cam)
            right = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            sim_disp = float(np.linalg.norm(p_arr[k, :2] - p0[:2]))
            step_rmse = float(np.sqrt(np.mean(np.square(err_arr[k]))))
            _draw_hud(
                right,
                "2. Roban S17 Closed-Loop Sim (HEFT 500 Hz)",
                f"t={t_rel:5.2f}s | XY={sim_disp:4.2f}m | tilt={tilt_arr[k]:4.1f}deg | rmse={step_rmse:4.2f}rad",
                (180, 225, 255),
                badge="SIMULATION ONLY",
            )

            pair = np.hstack([left, right])
            cv2.line(pair, (panel_size, 0), (panel_size, panel_size), (85, 92, 102), 2)
            writer.write(pair)
            if fi in kf_indices:
                kf_frames.append((t_rel, pair.copy()))
    finally:
        writer.release()
        renderer.close()

    _save_contact_sheet(kf_frames, out_png)
    out_webm = _transcode_webm(out_mp4)
    return {
        "clip": stem,
        "frames": len(refs),
        "duration_s": round(duration_s, 3),
        "survived": fall_reason is None,
        "fall_reason": fall_reason,
        "fall_s": fall_s,
        "ref_xy_displacement_m": round(float(np.linalg.norm(rp_arr[-1, :2] - rp_arr[0, :2])), 4),
        "sim_xy_displacement_m": round(float(np.linalg.norm(p_arr[-1, :2] - p0[:2])), 4),
        "max_tilt_deg": round(float(tilt_arr.max()), 3),
        "p95_tilt_deg": round(float(np.percentile(tilt_arr, 95)), 3),
        "min_pelvis_z_m": round(float(p_arr[:, 2].min()), 4),
        "joint_rmse_rad": round(rmse_all, 4),
        "files": {
            "mp4": str(out_mp4),
            "webm": None if out_webm is None else str(out_webm),
            "keyframes_png": str(out_png),
        },
        "render_wall_s": round(time.perf_counter() - t_wall0, 2),
    }


def _hold_ref_n(ref: RobotReference, last_published: RobotReference | None, status: str) -> RobotReference:
    """Variable-DoF hold reference (works for both 29-DoF G1 and 21-DoF Roban S17)."""
    if status in VALID_TRACKING_STATUS:
        raise ValueError("a hold is never trackable")
    base = last_published if last_published is not None else ref
    n_j = int(len(base.joint_pos_rad))
    return RobotReference(
        seq=int(ref.seq),
        t_capture_s=float(ref.t_capture_s),
        t_host_publish_s=math.nan,
        root_pos_m=np.array(base.root_pos_m, dtype=np.float64),
        root_quat_wxyz=np.array(base.root_quat_wxyz, dtype=np.float64),
        joint_pos_rad=np.array(base.joint_pos_rad, dtype=np.float64),
        root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
        root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
        joint_vel_rad_s=np.zeros(n_j, dtype=np.float64),
        status=status,
        source=ref.source,
    )


def _load_nov18_turn_skeletons(episode: str) -> tuple[list[Skeleton3D], list]:
    """Replay logged 50 Hz 2D keypoints through Perception3DPipeline to recover exact Skeleton3D + covariance_m2."""
    if episode not in NOV18_TURN_EPISODES:
        raise ValueError(f"Unknown Nov 18 turn episode {episode!r}; known: {sorted(NOV18_TURN_EPISODES)}")
    ep = NOV18_TURN_EPISODES[episode]
    npz_path = OUTPUT_ROOT / "vision" / ep["run"] / "log.npz"
    calib_path = OUTPUT_ROOT / NOV18_CALIB_REL
    if not npz_path.is_file():
        raise FileNotFoundError(f"Vision log not found: {npz_path}")
    if not calib_path.is_file():
        raise FileNotFoundError(f"Rig calibration not found: {calib_path}")

    z = np.load(npz_path, allow_pickle=True)
    serials = tuple(str(s) for s in z["camera_serials"])
    rig = load_rig_calibration_json(calib_path, serial_order=list(serials))
    s0, s1 = int(ep["start"]), min(int(ep["stop"]), int(len(z["seq"])))
    uvc = z["uvc"][s0:s1]
    tc = np.asarray(z["t_capture_s"][s0:s1], dtype=np.float64)
    seq = np.asarray(z["seq"][s0:s1], dtype=np.int64)

    pipe = Perception3DPipeline(None, rig, copy.deepcopy(load_perception_config()))
    sks: list[Skeleton3D] = []
    gates: list = []
    for k in range(len(seq)):
        k2d = Keypoints2D(seq=int(seq[k]), t_capture_s=float(tc[k]), uvc=uvc[k],
                          camera_serials=serials, backend="replay:nov18_turn")
        sks.append(pipe.process_keypoints(k2d))
        gates.append(pipe.last_gate)
    return sks, gates


def _retarget_with_veto(rt, sks: list[Skeleton3D], gates: list, *, n_joints: int, streak: int) -> dict:
    """Run retargeter causally with production vision_process.published_status veto and collect diagnostics."""
    rt.reset()
    refs: list[RobotReference] = []
    Q, DQ, T, ST = [], [], [], []
    used_2v_flags: list[bool] = []
    r_leg_held = 0
    l_leg_held = 0
    last_pub: RobotReference | None = None
    for sk, g in zip(sks, gates):
        ref = rt.step(sk)
        ref.validate(n_joints=n_joints)
        st, _ = published_status(ref.status, sk.tracking_state, g, streak)
        pub = ref if st is None else _hold_ref_n(ref, last_pub, st)
        last_pub = pub
        dg = getattr(rt, "last_diagnostics", None)
        hg = set(getattr(dg, "held_groups", ()))
        if pub.status == "tracking":
            r_leg_held += int("right_leg" in hg)
            l_leg_held += int("left_leg" in hg)
        used_2v_flags.append(bool(getattr(dg, "two_view_bridged", ())))
        refs.append(pub)
        Q.append(pub.to_q())
        DQ.append(pub.to_dq())
        T.append(float(sk.t_capture_s))
        ST.append(str(pub.status))

    q_arr = np.asarray(Q, dtype=np.float64)
    dq_arr = np.asarray(DQ, dtype=np.float64)
    t_arr = np.asarray(T, dtype=np.float64)
    st_arr = np.asarray(ST)
    valid = np.isin(st_arr, VALID_TRACKING_STATUS) & np.all(np.isfinite(q_arr), axis=1) & np.all(np.isfinite(dq_arr), axis=1)
    out = {
        "references": refs,
        "t": t_arr,
        "status": st_arr,
        "valid": valid,
        "used_2v": np.asarray(used_2v_flags, dtype=bool),
        "r_leg_held_frames": int(r_leg_held),
        "l_leg_held_frames": int(l_leg_held),
        "two_view_used_frames": int(sum(used_2v_flags)),
    }
    if n_joints == 29:
        out["q36"] = q_arr
        out["dq35"] = dq_arr
    else:
        out["q"] = q_arr
        out["dq"] = dq_arr
    return out


def render_nov18_turn_episode(
    episode: str,
    out_dir: Path,
    *,
    g1_preview_s: float = 0.25,
    roban_preview_s: float = 0.16,
    stand_prefix_s: float = 2.0,
    engage_after_s: float = 0.5,
    panel_size: int = 480,
    fps: int = 25,
) -> dict:
    """Render 2x2 comparison on a real 50 Hz Nov 18 turning session:
      [TL] 4-Cam 50 Hz Human 3D Skeleton (yellow=2v limbs, red=gated frames)
      [TR] Unitree G1 Default Mainline (3v GMR + SONIC v1.1)
      [BL] Unitree G1 New Route 1 (r1: GMR-MHE + SONIC v1.1)
      [BR] Leju Roban S17 (KeypointIK + HEFT 21-DoF)
    """
    import cv2
    import mujoco
    from ..retargeting.gmr_backend import GmrRetargeter

    t_wall0 = time.perf_counter()
    sks, gates = _load_nov18_turn_skeletons(episode)
    op_xy = operator_xy_summary(sks)
    streak = int(load_config("vision_process")["publish_veto"]["degraded_streak_frames"])
    g1_spec = load_robot_spec("robot_g1_29dof")

    # 1) Run all 3 retargeters causally from frame 0 with production publish veto
    def_full = _retarget_with_veto(GmrRetargeter(spec=g1_spec), sks, gates, n_joints=29, streak=streak)
    r1_full = _retarget_with_veto(GmrMheRetargeter(spec=g1_spec), sks, gates, n_joints=29, streak=streak)
    rb_full = _retarget_with_veto(KeypointIKRetargeter("retarget_keypoint_ik_roban_s17"), sks, gates, n_joints=21, streak=streak)

    if not (def_full["valid"].any() and r1_full["valid"].any() and rb_full["valid"].any()):
        raise ValueError(f"Episode {episode!r} lacks tracked frames across default / r1 / roban")

    k_start = max(
        int(np.flatnonzero(def_full["valid"])[0]),
        int(np.flatnonzero(r1_full["valid"])[0]),
        int(np.flatnonzero(rb_full["valid"])[0]),
    )
    skel_sub = sks[k_start:]
    def_stream = _slice_stream(def_full, k_start)
    r1_stream = _slice_stream(r1_full, k_start)
    rb_stream = _slice_stream(rb_full, k_start)
    t_cap = def_stream["t"]
    t0_cap = float(t_cap[0])

    # 2) Unitree G1 Default & New r1 closed-loop simulations (identical G1Controller + TwistPlant)
    g1_policy_def, g1_pol_cfg, _ = load_policy("sonic", sim=True, preview_s=g1_preview_s)
    g1_plant_variant = policy_sim_plant_variant(g1_policy_def)
    g1_ctrl_cfg = apply_alignment_overrides(
        bind_policy_controller_config(load_config("wbc_controller"), g1_policy_def, spec=g1_spec),
        no_alignment=True,
    )
    g1_xml, _ = prepare_sim_assets(g1_pol_cfg)

    def_traces: dict = {}
    def_summary = evaluate_controller_episode(
        def_stream,
        ctrl_cfg=g1_ctrl_cfg,
        twist_cfg=g1_pol_cfg,
        spec=g1_spec,
        xml=g1_xml,
        policy=g1_policy_def,
        plant_variant=g1_plant_variant,
        stand_prefix_s=stand_prefix_s,
        ramp_mode="handoff",
        traces_out=def_traces,
        engage_after_s=engage_after_s,
    )
    def_summary.update(
        r_leg_held_frames=def_full["r_leg_held_frames"],
        l_leg_held_frames=def_full["l_leg_held_frames"],
        two_view_used_frames=def_full["two_view_used_frames"],
    )

    g1_policy_r1, _, _ = load_policy("sonic", sim=True, preview_s=g1_preview_s)
    r1_traces: dict = {}
    r1_summary = evaluate_controller_episode(
        r1_stream,
        ctrl_cfg=g1_ctrl_cfg,
        twist_cfg=g1_pol_cfg,
        spec=g1_spec,
        xml=g1_xml,
        policy=g1_policy_r1,
        plant_variant=g1_plant_variant,
        stand_prefix_s=stand_prefix_s,
        ramp_mode="handoff",
        traces_out=r1_traces,
        engage_after_s=engage_after_s,
    )
    r1_summary.update(
        r_leg_held_frames=r1_full["r_leg_held_frames"],
        l_leg_held_frames=r1_full["l_leg_held_frames"],
        two_view_used_frames=r1_full["two_view_used_frames"],
    )

    # 3) Leju Roban S17 closed-loop simulation on the exact same 50 Hz stream & schedule
    rb_summary, rb_traces, rb_plant = _evaluate_roban_controller_episode(
        rb_stream,
        preview_s=roban_preview_s,
        stand_prefix_s=stand_prefix_s,
        ramp_mode="handoff",
        no_alignment=True,
        engage_after_s=engage_after_s,
    )

    # 4) Render synchronized 2x2 video
    g1_model = mujoco.MjModel.from_xml_path(str(g1_xml))
    g1_data_def = mujoco.MjData(g1_model)
    g1_data_r1 = mujoco.MjData(g1_model)
    g1_render = mujoco.Renderer(g1_model, panel_size, panel_size)
    g1_plant_ref = TwistPlant(g1_xml, g1_pol_cfg, g1_spec, variant=g1_plant_variant)

    rb_model = rb_plant.model
    rb_data = mujoco.MjData(rb_model)
    rb_render = mujoco.Renderer(rb_model, panel_size, panel_size)

    init_quat = heading_quat_wxyz(r1_stream["references"][0].root_quat_wxyz)
    yaw0_deg = math.degrees(yaw_from_quat_wxyz(init_quat))
    cam_az = (yaw0_deg + 145.0) % 360.0
    cam_el = -16.0

    cam_g1 = mujoco.MjvCamera()
    cam_g1.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_g1.distance = 2.75
    cam_g1.azimuth = cam_az
    cam_g1.elevation = cam_el

    cam_rb = mujoco.MjvCamera()
    cam_rb.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_rb.distance = 2.60
    cam_rb.azimuth = cam_az
    cam_rb.elevation = cam_el

    def_t = np.asarray(def_traces["t"], dtype=np.float64)
    r1_t = np.asarray(r1_traces["t"], dtype=np.float64)
    rb_t = np.asarray(rb_traces["t"], dtype=np.float64)
    duration_s = float(min(def_t[-1], r1_t[-1], rb_t[-1]))
    n_frames = int(math.floor(duration_s * fps)) + 1

    tr_idx = [KP[n] for n in TRUNK]
    hip_xyz_all = np.zeros((len(skel_sub), 3), dtype=np.float64)
    last_hip = np.array([0.0, 0.0, 0.9], dtype=np.float64)
    for i, sk in enumerate(skel_sub):
        if np.all(sk.valid[tr_idx]) and np.all(np.isfinite(sk.points_m[tr_idx])):
            last_hip = 0.5 * (sk.points_m[KP["left_hip"]] + sk.points_m[KP["right_hip"]])
        hip_xyz_all[i] = last_hip

    active_start = min(duration_s - 0.5, stand_prefix_s + 1.0)
    active_span = max(0.5, duration_s - active_start)
    kf_times = [active_start + frac * active_span for frac in (0.15, 0.42, 0.68, 0.92)]
    kf_indices = {min(n_frames - 1, max(0, int(round(ts * fps)))) for ts in kf_times}
    kf_frames: list[tuple[float, np.ndarray]] = []

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"nov18_turn_{episode}"
    out_mp4 = out_dir / f"{stem}.mp4"
    out_png = out_dir / f"{stem}_keyframes.png"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * panel_size, 2 * panel_size))

    def_p0 = np.asarray(def_traces["pelvis_pos"][0, :2], dtype=np.float64)
    r1_p0 = np.asarray(r1_traces["pelvis_pos"][0, :2], dtype=np.float64)
    rb_p0 = np.asarray(rb_traces["pelvis_pos"][0, :2], dtype=np.float64)
    hip_trail: list[np.ndarray] = []
    hip_path = 0.0
    prev_hip_xy: np.ndarray | None = None

    def _short_fb(fb: str) -> str:
        return {"tracking": "TRK", "hold": "HOLD", "returning_to_stance": "RET", "stance": "STNC", "recovering": "REC"}.get(fb, fb[:4].upper())

    try:
        for fi in range(n_frames):
            t_s = fi / float(fps)
            if t_s < stand_prefix_s:
                hk = 0
            else:
                hk = int(np.searchsorted(t_cap, t0_cap + (t_s - stand_prefix_s) + 1e-9, side="right") - 1)
                hk = min(max(hk, 0), len(skel_sub) - 1)

            sk_now = skel_sub[hk]
            hip_now = hip_xyz_all[hk]
            is_gated = (r1_stream["references"][hk].status != "tracking") or (int(np.min(sk_now.n_views[tr_idx])) < 3)
            if not is_gated:
                if prev_hip_xy is not None:
                    hip_path += float(np.linalg.norm(hip_now[:2] - prev_hip_xy))
                prev_hip_xy = hip_now[:2].copy()
                hip_trail.append(hip_now[:2].copy())
            look_hip = hip_trail[-1] if hip_trail else hip_now[:2]
            hip_net = float(np.linalg.norm(look_hip - hip_xyz_all[0, :2]))
            has_2v_leg = bool(r1_stream["used_2v"][hk])

            # Panel 1 (TL): Human 3D Skeleton (50 Hz Nov 18)
            p_human = _render_human_skeleton_panel(
                sk_now,
                np.asarray(hip_trail, dtype=np.float64) if hip_trail else np.zeros((0, 2)),
                lookat=np.array([look_hip[0], look_hip[1], 0.88]),
                distance=3.15,
                azimuth_deg=cam_az,
                elevation_deg=cam_el,
                width=panel_size,
                height=panel_size,
                title=f"1. Human 3D 50Hz ({episode})",
                subtitle=f"t={t_s:5.2f}s | net={hip_net:4.2f}m path={hip_path:4.2f}m | {'GATED' if is_gated else ('2v-LEG' if has_2v_leg else sk_now.tracking_state)}",
                gated=is_gated,
                highlight_2v=True,
            )

            # Panel 2 (TR): Unitree G1 Default (3v GMR + SONIC)
            dk = min(max(int(np.searchsorted(def_t, t_s + 1e-9, side="right") - 1), 0), len(def_t) - 1)
            d_pos = def_traces["pelvis_pos"][dk]
            d_quat = def_traces["pelvis_quat"][dk]
            g1_data_def.qpos[:] = 0.0
            g1_data_def.qpos[0:3] = d_pos
            g1_data_def.qpos[3:7] = d_quat / np.linalg.norm(d_quat)
            g1_data_def.qpos[g1_plant_ref.qadr] = def_traces["q29"][dk][g1_plant_ref.sdk_idx]
            mujoco.mj_kinematics(g1_model, g1_data_def)
            cam_g1.lookat[:] = [d_pos[0], d_pos[1], 0.72]
            g1_render.update_scene(g1_data_def, camera=cam_g1)
            p_def = cv2.cvtColor(g1_render.render(), cv2.COLOR_RGB2BGR)
            d_net = float(np.linalg.norm(d_pos[:2] - def_p0))
            d_fb = _short_fb(str(def_traces["fallback"][dk]))
            _draw_hud(
                p_def,
                "2. G1 Default (3v GMR + SONIC v1.1)",
                f"t={t_s:5.2f}s | {def_traces['phase'][dk]}/{d_fb} | tilt={def_traces['tilt_deg'][dk]:4.1f}deg | XY={d_net:4.2f}m",
                (255, 225, 145) if d_fb != "TRK" else (190, 255, 190),
                badge="SIMULATION ONLY",
            )

            # Panel 3 (BL): Unitree G1 New Route 1 (GMR-MHE + SONIC)
            mk = min(max(int(np.searchsorted(r1_t, t_s + 1e-9, side="right") - 1), 0), len(r1_t) - 1)
            m_pos = r1_traces["pelvis_pos"][mk]
            m_quat = r1_traces["pelvis_quat"][mk]
            g1_data_r1.qpos[:] = 0.0
            g1_data_r1.qpos[0:3] = m_pos
            g1_data_r1.qpos[3:7] = m_quat / np.linalg.norm(m_quat)
            g1_data_r1.qpos[g1_plant_ref.qadr] = r1_traces["q29"][mk][g1_plant_ref.sdk_idx]
            mujoco.mj_kinematics(g1_model, g1_data_r1)
            cam_g1.lookat[:] = [m_pos[0], m_pos[1], 0.72]
            g1_render.update_scene(g1_data_r1, camera=cam_g1)
            p_r1 = cv2.cvtColor(g1_render.render(), cv2.COLOR_RGB2BGR)
            m_net = float(np.linalg.norm(m_pos[:2] - r1_p0))
            m_fb = _short_fb(str(r1_traces["fallback"][mk]))
            tag_2v = " [2v]" if has_2v_leg else ""
            _draw_hud(
                p_r1,
                "3. G1 New r1 (GMR-MHE + SONIC v1.1)",
                f"t={t_s:5.2f}s | {r1_traces['phase'][mk]}/{m_fb}{tag_2v} | tilt={r1_traces['tilt_deg'][mk]:4.1f}deg | XY={m_net:4.2f}m",
                (140, 255, 210),
                badge="SIMULATION ONLY",
            )

            # Panel 4 (BR): Leju Roban S17 (KeypointIK + HEFT)
            rk = min(max(int(np.searchsorted(rb_t, t_s + 1e-9, side="right") - 1), 0), len(rb_t) - 1)
            r_pos = rb_traces["pelvis_pos"][rk]
            r_quat = rb_traces["pelvis_quat"][rk]
            rb_data.qpos[:] = rb_model.qpos0
            rb_data.qpos[0:3] = r_pos
            rb_data.qpos[3:7] = r_quat / np.linalg.norm(r_quat)
            rb_data.qpos[rb_plant.qadr] = rb_traces["q21"][rk]
            mujoco.mj_kinematics(rb_model, rb_data)
            cam_rb.lookat[:] = [r_pos[0], r_pos[1], 0.64]
            rb_render.update_scene(rb_data, camera=cam_rb)
            p_rb = cv2.cvtColor(rb_render.render(), cv2.COLOR_RGB2BGR)
            r_net = float(np.linalg.norm(r_pos[:2] - rb_p0))
            r_fb = _short_fb(str(rb_traces["fallback"][rk]))
            _draw_hud(
                p_rb,
                "4. Leju Roban S17 Sim (IK + HEFT 21-DoF)",
                f"t={t_s:5.2f}s | {rb_traces['phase'][rk]}/{r_fb} | tilt={rb_traces['tilt_deg'][rk]:4.1f}deg | XY={r_net:4.2f}m",
                (180, 225, 255),
                badge="SIMULATION ONLY",
            )

            top = np.hstack([p_human, p_def])
            bot = np.hstack([p_r1, p_rb])
            grid = np.vstack([top, bot])
            cv2.line(grid, (panel_size, 0), (panel_size, 2 * panel_size), (85, 92, 102), 2)
            cv2.line(grid, (0, panel_size), (2 * panel_size, panel_size), (85, 92, 102), 2)
            writer.write(grid)
            if fi in kf_indices:
                kf_frames.append((t_s, grid.copy()))
    finally:
        writer.release()
        g1_render.close()
        rb_render.close()

    _save_contact_sheet(kf_frames, out_png)
    out_webm = _transcode_webm(out_mp4)
    return {
        "clip": stem,
        "episode": episode,
        "duration_s": round(duration_s, 3),
        "stand_prefix_s": stand_prefix_s,
        "engage_after_s": engage_after_s,
        "k_start": k_start,
        "operator_xy": op_xy,
        "g1_default_summary": def_summary,
        "g1_r1_mhe_summary": r1_summary,
        "roban_summary": rb_summary,
        "files": {
            "mp4": str(out_mp4),
            "webm": None if out_webm is None else str(out_webm),
            "keyframes_png": str(out_png),
        },
        "render_wall_s": round(time.perf_counter() - t_wall0, 2),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--modes",
        default="cross_robot,roban_walk_csv",
        help="comma-separated: cross_robot,nov18_turn,roban_walk_csv",
    )
    ap.add_argument("--episodes", default="walk_w4,walk_w0", help="comma-separated WALK_JSONL_EPISODES for cross_robot")
    ap.add_argument(
        "--nov18-episodes",
        default="035713_turn,041508_turn",
        help="comma-separated NOV18_TURN_EPISODES for nov18_turn",
    )
    ap.add_argument("--g1-policy", default="sonic", help="G1 policy name (default: sonic)")
    ap.add_argument("--g1-preview-s", type=float, default=0.25)
    ap.add_argument("--roban-preview-s", type=float, default=0.16)
    ap.add_argument("--stand-prefix-s", type=float, default=1.5)
    ap.add_argument("--panel-size", type=int, default=480)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--run-name", default=None)
    a = ap.parse_args(argv)

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    episodes = [e.strip() for e in a.episodes.split(",") if e.strip()]
    nov18_episodes = [e.strip() for e in a.nov18_episodes.split(",") if e.strip()]
    out_dir = output_dir("roban_comparison", a.run_name or time.strftime("%Y%m%d_%H%M%S"))

    report: dict = {
        "label": "SIMULATION ONLY: MuJoCo visual comparison of Unitree G1 (29-DoF) and Leju Roban S17 (21-DoF).",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out_dir": str(out_dir),
        "clips": {},
    }

    if "cross_robot" in modes:
        for ep in episodes:
            res = render_cross_robot_episode(
                ep,
                out_dir,
                g1_policy_name=a.g1_policy,
                g1_preview_s=a.g1_preview_s,
                roban_preview_s=a.roban_preview_s,
                stand_prefix_s=a.stand_prefix_s,
                panel_size=a.panel_size,
                fps=a.fps,
            )
            report["clips"][res["clip"]] = res
            print(json.dumps({res["clip"]: {k: v for k, v in res.items() if k != "clip"}}, indent=2, default=str), flush=True)

    if "nov18_turn" in modes:
        for ep in nov18_episodes:
            res = render_nov18_turn_episode(
                ep,
                out_dir,
                g1_preview_s=a.g1_preview_s,
                roban_preview_s=a.roban_preview_s,
                stand_prefix_s=max(2.0, a.stand_prefix_s),
                panel_size=a.panel_size,
                fps=a.fps,
            )
            report["clips"][res["clip"]] = res
            print(json.dumps({res["clip"]: {k: v for k, v in res.items() if k != "clip"}}, indent=2, default=str), flush=True)

    if "roban_walk_csv" in modes:
        res = render_roban_walk_csv(
            out_dir,
            preview_s=a.roban_preview_s,
            panel_size=a.panel_size,
            fps=a.fps,
        )
        report["clips"][res["clip"]] = res
        print(json.dumps({res["clip"]: {k: v for k, v in res.items() if k != "clip"}}, indent=2, default=str), flush=True)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("summary:", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
