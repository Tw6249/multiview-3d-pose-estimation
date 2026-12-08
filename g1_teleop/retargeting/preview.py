"""Optional MuJoCo offscreen preview: a RobotReference sequence (q36) rendered to an mp4 under outputs/g1_teleop/.

Input    q36 (T, 36) = [root xyz m (W), root quat wxyz (W), 29 joints rad SDK order] (RobotReference.to_q36()),
         t_s (T,) capture seconds (only the spacing is used: frames are written at a fixed fps and the video time
         follows the sample index, so gaps in t_s are NOT reproduced), optional per-frame status strings shown as a
         coloured bar (green tracking, yellow calibrating, red otherwise), the kinematic model of robot_model.py.
Output   mp4 path (mp4v codec through OpenCV). The camera tracks the pelvis from the front-left. Kinematics only
         (mj_kinematics; no dynamics, no contacts): a picture of the REFERENCE, not of a robot motion.
Env      MUJOCO_GL is read by mujoco at import time; the tools set MUJOCO_GL=egl before importing mujoco (headless GPU
         rendering). If mujoco was already imported without a usable GL backend, rendering raises RuntimeError.
Failure  ValueError on malformed input; RuntimeError when OpenCV (vision runtime only) or a GL context is missing or
         the writer cannot be opened. Nothing is written on failure apart from a possibly empty file.
Verified g1_teleop/tests/test_retarget_replay_tool.py renders a short replay in a subprocess (MUJOCO_GL=egl) and checks
         the file and its frame count.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

STATUS_COLOURS_BGR = {"tracking": (60, 180, 60), "recovering": (60, 180, 60), "calibrating": (40, 200, 230)}


def render_reference_video(q36: np.ndarray, out_path: str | Path, *, model, status=None, fps: float = 30.0,
                           width: int = 640, height: int = 480, distance_m: float = 3.0,
                           azimuth_deg: float = 150.0, elevation_deg: float = -15.0) -> Path:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    try:
        import cv2
    except ImportError as e:                                    # robot runtime has no OpenCV
        raise RuntimeError("preview needs OpenCV (vision runtime)") from e
    q = np.asarray(q36, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != model.nq or q.shape[0] == 0:
        raise ValueError(f"q36 must be (T, {model.nq}) with T > 0, got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("q36 must be finite")
    if status is not None and len(status) != q.shape[0]:
        raise ValueError("status must have one entry per frame")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        renderer = mujoco.Renderer(model, int(height), int(width))
    except Exception as e:                                      # no GL backend / context
        raise RuntimeError(f"MuJoCo offscreen renderer unavailable (MUJOCO_GL={os.environ.get('MUJOCO_GL')}): {e}") from e
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (int(width), int(height)))
    if not writer.isOpened():
        renderer.close()
        raise RuntimeError(f"cannot open video writer for {out}")
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = float(distance_m), float(azimuth_deg), float(elevation_deg)
    try:
        for k in range(q.shape[0]):
            data.qpos[:] = q[k]
            mujoco.mj_kinematics(model, data)
            cam.lookat[:] = [q[k, 0], q[k, 1], 0.6]
            renderer.update_scene(data, camera=cam)
            img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            if status is not None:
                colour = STATUS_COLOURS_BGR.get(str(status[k]), (40, 40, 220))
                img[:12, :] = colour
                cv2.putText(img, f"{k:5d} {status[k]}", (8, int(height) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(img)
    finally:
        writer.release()
        renderer.close()
    return out
