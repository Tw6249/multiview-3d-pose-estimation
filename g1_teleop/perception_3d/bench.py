"""Timing harness for the 2D keypoint backends (重构方案 §3.4: P50 / P99 per stage and per detection policy). New
file (no port); the timing protocol follows the old measurements (batch-4 crop + infer + decode; YOLOX on 4 views).

Input:   a Keypoint2DBackend, a RigCalibration and FrameBundles from
         (a) synthetic_bundles(): random smooth texture on the rig's image size (no person: the pose output is weak,
             so every_n re-detects and on_loss detects on every view each bundle; a worst case, not steady state), or
         (b) image_dir_bundles(): a recorded directory of per-camera image files, layout <dir>/<frame>/<serial>.<ext>
             or <dir>/<serial>/<frame>.<ext> (png / jpg / bmp / npy; npy = raw BayerRG8 or Mono8), or
         (c) a camera_rig.recorder raw recording (RawReplay(path).bundles(); format g1_teleop.raw_bundles v1).
Output:  dict per policy: stage percentiles {p50, p95, p99, max, mean, n} in ms for debayer / detect / crop / pose /
         decode / total, detector calls per bundle, re-run counts, prior usability counts; written as JSON under
         outputs/g1_teleop/perc_2d/bench/ by tools/bench_perception.py.
Units / time: milliseconds of host perf_counter wall time inside backend.infer (stage_ms); bundle capture times
         t_capture_s are synthetic (k / fps) for (a) and (b).
Failure: an empty input raises ValueError; a backend error propagates (no silent skip). Timing on a GPU shared with
         other processes is indicative only and is labelled with the GPU utilisation sampled before the run.
Verification: g1_teleop/tests/test_perc_2d_bench.py runs the harness end to end with mock detector / pose runner
         (synthetic bundles and a RawRecorder recording), checks the report structure and that the per-stage sample
         counts equal the number of bundles, and checks the diagnostic DLT on exactly projected points.

The crop-prior loop: the 2D backend's crops come from the previous Skeleton3D. In the real pipeline that is
Perception3D's output (perception_3d triangulation + filter, another work package). Here diagnostic_dlt_skeleton()
closes the loop with a minimal, unfiltered, confidence-thresholded linear triangulation of the backend's own output.
It is a BENCH / REPLAY DIAGNOSTIC, not the perception_3d triangulator, and its points are never a pipeline output.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from ..contracts.camera import CameraCalibration, RigCalibration
from ..contracts.keypoints import CORE_TRACKING_JOINTS, KP, NUM_KEYPOINTS, TRUNK, indices
from ..contracts.messages import FrameBundle, Keypoints2D, Skeleton3D
from ..eval.metrics import latency_summary

STAGE_KEYS = ("debayer", "detect", "crop", "pose", "decode", "total")
_CORE = indices(CORE_TRACKING_JOINTS)
_TRUNK = indices(TRUNK)


# ---- inputs -----------------------------------------------------------------------------------------------------------
def standing_skeleton_m(x: float = 0.0, y: float = 0.0, yaw_rad: float = 0.0) -> np.ndarray:
    """A plausible standing adult (about 1.70 m) facing +X at (x, y) on the floor, golden-27 order, world W, metres.
    Synthetic geometry for crop placement in benchmarks only."""
    p = {
        "nose": (0.09, 0.00, 1.62), "left_eye": (0.07, 0.035, 1.66), "right_eye": (0.07, -0.035, 1.66),
        "left_ear": (0.00, 0.075, 1.63), "right_ear": (0.00, -0.075, 1.63),
        "left_shoulder": (0.00, 0.19, 1.42), "right_shoulder": (0.00, -0.19, 1.42),
        "left_elbow": (0.00, 0.22, 1.12), "right_elbow": (0.00, -0.22, 1.12),
        "left_wrist": (0.02, 0.23, 0.86), "right_wrist": (0.02, -0.23, 0.86),
        "left_hip": (0.00, 0.10, 0.92), "right_hip": (0.00, -0.10, 0.92),
        "left_knee": (0.02, 0.10, 0.50), "right_knee": (0.02, -0.10, 0.50),
        "left_ankle": (0.00, 0.10, 0.08), "right_ankle": (0.00, -0.10, 0.08),
        "left_big_toe": (0.18, 0.08, 0.02), "left_small_toe": (0.15, 0.14, 0.02), "left_heel": (-0.05, 0.10, 0.03),
        "right_big_toe": (0.18, -0.08, 0.02), "right_small_toe": (0.15, -0.14, 0.02),
        "right_heel": (-0.05, -0.10, 0.03),
        "left_index_mcp": (0.05, 0.22, 0.78), "left_pinky_mcp": (0.00, 0.25, 0.78),
        "right_index_mcp": (0.05, -0.22, 0.78), "right_pinky_mcp": (0.00, -0.25, 0.78),
    }
    pts = np.array([p[n] for n in sorted(p, key=lambda k: KP[k])], dtype=np.float64)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return pts @ R.T + np.array([x, y, 0.0])


def look_at_camera(serial: str, centre_w, target_w, size_wh=(812, 620), focal_px: float = 690.0,
                   dist=(0.0, 0.0, 0.0, 0.0, 0.0)) -> CameraCalibration:
    """Synthetic pinhole camera at centre_w looking at target_w (OpenCV axes: x right, y down, z forward; world +Z
    up). Default intrinsics resemble the 2x2-binned rig (812x620, f ~ 690 px)."""
    c = np.asarray(centre_w, dtype=np.float64)
    f = np.asarray(target_w, dtype=np.float64) - c
    f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    w, h = size_wh
    K = np.array([[focal_px, 0.0, w / 2.0], [0.0, focal_px, h / 2.0], [0.0, 0.0, 1.0]])
    return CameraCalibration(serial, (int(w), int(h)), K, np.asarray(dist, dtype=np.float64), R, -R @ c)


def synthetic_rig(n_cams: int = 4, size_wh=(812, 620), radius_m: float = 3.0, height_m: float = 1.4,
                  target_w=(0.0, 0.0, 0.9), dist=(-0.11, 0.065, 0.0, 0.0, 0.0)) -> RigCalibration:
    """n cameras on a circle around the origin looking at a standing person (synthetic; tests and benches)."""
    cams = []
    for i in range(n_cams):
        a = 2.0 * math.pi * (i + 0.5) / n_cams
        cams.append(look_at_camera(f"SYN{i}", (radius_m * math.cos(a), radius_m * math.sin(a), height_m), target_w,
                                   size_wh, dist=dist))
    rig = RigCalibration(tuple(cams), source="synthetic_rig")
    rig.validate()
    return rig


def skeleton_message(points_m: np.ndarray, t_capture_s: float, seq: int = 0, backend: str = "synthetic",
                     n_views: int = 4) -> Skeleton3D:
    pts = np.asarray(points_m, dtype=np.float64).copy()
    valid = np.all(np.isfinite(pts), axis=1)
    pts[~valid] = np.nan
    nv = np.where(valid, n_views, 0).astype(np.int64)
    return Skeleton3D(seq=seq, t_capture_s=float(t_capture_s), points_m=pts, valid=valid, n_views=nv,
                      reproj_px=np.where(valid, 1.0, np.nan), tracking_state="OK" if valid[_TRUNK].all() else "LOST",
                      filtered="none", backend=backend)


def smooth_texture(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Random smooth colour texture (H, W, 3) uint8: upsampled low-resolution noise plus fine noise."""
    import cv2
    low = rng.integers(0, 256, size=(max(2, h // 16), max(2, w // 16), 3), dtype=np.uint8)
    img = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.int16)
    img += rng.integers(-12, 13, size=(h, w, 3), dtype=np.int16)
    return np.clip(img, 0, 255).astype(np.uint8)


def synthetic_bundles(rig: RigCalibration, n_bundles: int, *, pixel_format: str = "BayerRG8", fps: float = 60.0,
                      seed: int = 0, n_unique: int = 8) -> list[FrameBundle]:
    """FrameBundles of random texture at the rig's image sizes (n_unique distinct bundles, cycled)."""
    from .debayer import rggb_mosaic_from_bgr
    if n_bundles < 1:
        raise ValueError("n_bundles must be >= 1")
    rng = np.random.default_rng(seed)
    uniq = []
    for _ in range(min(n_unique, n_bundles)):
        views = []
        for cam in rig.cameras:
            w, h = cam.image_size_wh
            bgr = smooth_texture(rng, h, w)
            views.append(rggb_mosaic_from_bgr(bgr) if pixel_format == "BayerRG8" else
                         (bgr[..., 1].copy() if pixel_format == "Mono8" else bgr))
        uniq.append(np.stack(views))
    return [_bundle(k, uniq[k % len(uniq)], pixel_format, rig.serials, k / fps) for k in range(n_bundles)]


def _bundle(seq: int, images: np.ndarray, pixel_format: str, serials, t: float) -> FrameBundle:
    n = len(serials)
    return FrameBundle(seq=int(seq), t_capture_s=float(t), t_host_rx_s=float(t), images=images,
                       pixel_format=pixel_format, valid_cam_mask=np.ones(n, dtype=bool),
                       dev_timestamps_s=np.full(n, float(t)), camera_serials=tuple(serials), exposure_us=5000.0)


_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".npy")


def _read_image(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    return img


def image_dir_frames(root: str | Path, serials) -> list[tuple[str, dict[str, Path]]]:
    """[(frame_id, {serial: file})] for <root>/<frame>/<serial>.<ext> or <root>/<serial>/<frame>.<ext>; only frames
    with a file for every serial are returned (sorted by frame id)."""
    root = Path(root)
    serials = list(serials)
    frames: dict[str, dict[str, Path]] = {}
    if all((root / s).is_dir() for s in serials):
        for s in serials:
            for f in (root / s).iterdir():
                if f.suffix.lower() in _IMG_EXT:
                    frames.setdefault(f.stem, {})[s] = f
    else:
        for d in root.iterdir():
            if not d.is_dir():
                continue
            for f in d.iterdir():
                if f.suffix.lower() in _IMG_EXT and f.stem in serials:
                    frames.setdefault(d.name, {})[f.stem] = f
    return [(k, frames[k]) for k in sorted(frames) if len(frames[k]) == len(serials)]


def image_dir_bundles(root: str | Path, rig: RigCalibration, *, pixel_format: str = "BGR8", fps: float = 60.0,
                      input_rb_swapped: bool = False, max_frames: int | None = None, repeat: int = 1,
                      resize_to_rig: bool = True) -> list[FrameBundle]:
    """Bundles from a directory of per-camera image files (camera order = rig.serials).

    input_rb_swapped: the colour files were written by the old live code (cv2.COLOR_BAYER_RG2BGR, R and B exchanged,
    e.g. data/calib_capture/calib_20261110); channels are exchanged back first. pixel_format BayerRG8 re-samples the
    colour image on a sensor-RGGB grid (to time the demosaic stage); repeat = each bundle repeated (a static
    person observed for `repeat` consecutive frames). Images of another size than the rig are resized when
    resize_to_rig (e.g. full-resolution captures with the 2x2-binning calibration)."""
    import cv2
    from .debayer import rggb_mosaic_from_bgr
    frames = image_dir_frames(root, rig.serials)
    if max_frames is not None:
        frames = frames[:max_frames]
    if not frames:
        raise ValueError(f"no complete {len(rig.serials)}-camera frame found under {root}")
    out = []
    k = 0
    for _, files in frames:
        views = []
        for cam in rig.cameras:
            img = _read_image(files[cam.serial])
            if img.ndim == 2 and pixel_format != "BGR8":
                raw = img
            else:
                bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                if input_rb_swapped:
                    bgr = np.ascontiguousarray(bgr[..., ::-1])
                w, h = cam.image_size_wh
                if (bgr.shape[1], bgr.shape[0]) != (w, h):
                    if not resize_to_rig:
                        raise ValueError(f"{files[cam.serial]}: size {bgr.shape[1]}x{bgr.shape[0]} != rig {w}x{h}")
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
                raw = (rggb_mosaic_from_bgr(bgr) if pixel_format == "BayerRG8" else
                       (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if pixel_format == "Mono8" else bgr))
            views.append(raw)
        imgs = np.stack(views)
        for _ in range(max(1, repeat)):
            out.append(_bundle(k, imgs, pixel_format, rig.serials, k / fps))
            k += 1
    return out


def raw_replay_bundles(path: str | Path, max_frames: int | None = None, start: int = 0) -> list[FrameBundle]:
    """FrameBundles [start, start + max_frames) of a camera_rig.recorder raw recording (RawReplay(path).bundles(),
    bit-identical to what was recorded; dropped bundles are not replayed). ImportError if camera_rig is absent."""
    from ..camera_rig.recorder import RawReplay   # optional, owned by the camera_rig work package
    rep = RawReplay(path)
    stop = None if max_frames is None else start + int(max_frames)
    out = list(rep.bundles(start=start, stop=stop))
    if not out:
        raise ValueError(f"{path}: no recorded bundle in [{start}, {stop})")
    return out


def raw_replay_calibration_asset(path: str | Path) -> str | None:
    """Calibration asset name stored in a raw recording's meta.json (None if the recording does not name one)."""
    from ..camera_rig.recorder import RawReplay
    cal = RawReplay(path).meta.get("calibration") or {}
    return cal.get("asset")


# ---- diagnostic triangulation (closes the crop-prior loop; not the pipeline triangulator) ----------------------------
def undistort_uv(uv: np.ndarray, cam: CameraCalibration) -> np.ndarray:
    import cv2
    pts = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, cam.K, cam.dist, P=cam.K).reshape(-1, 2)


def diagnostic_dlt_skeleton(k2d: Keypoints2D, rig: RigCalibration, *, min_conf: float = 0.30,
                            max_reproj_px: float = 25.0, min_views: int = 2) -> Skeleton3D:
    """Confidence-thresholded linear (DLT) triangulation of each golden-27 point from >= min_views cameras, after
    undistortion; points with mean reprojection error > max_reproj_px are dropped (NaN). DIAGNOSTIC ONLY."""
    cams = [rig.camera(s) for s in k2d.camera_serials]
    uvc = np.asarray(k2d.uvc, dtype=np.float64)
    n = len(cams)
    und = np.full((n, NUM_KEYPOINTS, 2), np.nan)
    for i, cam in enumerate(cams):
        ok = uvc[i, :, 2] >= min_conf
        if np.any(ok):
            und[i, ok] = undistort_uv(uvc[i, ok, :2], cam)
    P = np.stack([c.P for c in cams])
    pts = np.full((NUM_KEYPOINTS, 3), np.nan)
    nv = np.zeros(NUM_KEYPOINTS, dtype=np.int64)
    err = np.full(NUM_KEYPOINTS, np.nan)
    for j in range(NUM_KEYPOINTS):
        use = np.flatnonzero(np.isfinite(und[:, j, 0]) & (uvc[:, j, 2] >= min_conf))
        if use.size < min_views:
            continue
        X, e = dlt_point(P[use], und[use, j], uvc[use, j, 2])
        if X is None or not math.isfinite(e) or e > max_reproj_px:
            continue
        pts[j], nv[j], err[j] = X, use.size, e
    valid = np.all(np.isfinite(pts), axis=1)
    if not valid[_TRUNK].all():
        state = "LOST"
    elif np.any(nv[_CORE] < 2):
        state = "DEGRADED"
    else:
        state = "OK"
    return Skeleton3D(seq=int(k2d.seq), t_capture_s=float(k2d.t_capture_s), points_m=pts, valid=valid, n_views=nv,
                      reproj_px=err, tracking_state=state, filtered="none", backend=f"diagnostic_dlt:{k2d.backend}")


def dlt_point(P: np.ndarray, uv: np.ndarray, w: np.ndarray | None = None):
    """Weighted DLT of one point: P (V, 3, 4), undistorted uv (V, 2) -> (X (3,) or None, mean reprojection px)."""
    w = np.ones(len(uv)) if w is None else np.asarray(w, dtype=np.float64)
    rows = []
    for Pi, (u, v), wi in zip(P, uv, w):
        rows.append(wi * (u * Pi[2] - Pi[0]))
        rows.append(wi * (v * Pi[2] - Pi[1]))
    _, _, vt = np.linalg.svd(np.asarray(rows))
    Xh = vt[-1]
    if abs(Xh[3]) < 1e-12:
        return None, math.inf
    X = Xh[:3] / Xh[3]
    proj = np.einsum("vij,j->vi", P, np.r_[X, 1.0])
    if np.any(proj[:, 2] <= 0):
        return None, math.inf
    e = np.linalg.norm(proj[:, :2] / proj[:, 2:3] - uv, axis=1)
    return X, float(np.mean(e))


# ---- the harness ------------------------------------------------------------------------------------------------------
def gpu_utilisation() -> dict:
    """nvidia-smi snapshot (utilisation %, memory MiB) to label timing taken on a shared GPU; {} if unavailable."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,name",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        util, mem, name = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return {"gpu": name, "utilization_pct": float(util), "memory_used_mib": float(mem)}
    except Exception:  # noqa: BLE001 - a label, never a failure
        return {}


def run_policy(backend, bundles: list[FrameBundle], rig: RigCalibration, *, prior_source: str = "dlt",
               fixed_prior: Skeleton3D | None = None, warmup: int = 3) -> dict:
    """Run `backend` over `bundles` (its current policy) and summarise. prior_source: "dlt" = diagnostic DLT of the
    previous output (closed crop loop), "fixed" = `fixed_prior` re-stamped to the previous bundle time, "none"."""
    if not bundles:
        raise ValueError("no bundles")
    if prior_source not in ("dlt", "fixed", "none"):
        raise ValueError(f"prior_source {prior_source!r}")
    backend.reset()
    for b in bundles[:warmup]:
        backend.infer(b, rig, None)
    backend.reset()
    stages = {k: [] for k in STAGE_KEYS}
    det_views, reruns, prior_reasons, sources = [], [], {}, {}
    prior = None
    dlt_ms = []
    for b in bundles:
        k2d = backend.infer(b, rig, prior)
        for k in STAGE_KEYS:
            stages[k].append(float(k2d.stage_ms.get(k, math.nan)))
        info = getattr(backend, "last_info", {}) or {}
        det_views.append(int(info.get("detector_calls", len(info.get("detect_views", [])))))
        reruns.append(len(info.get("rerun_views", [])))
        prior_reasons[info.get("prior", "?")] = prior_reasons.get(info.get("prior", "?"), 0) + 1
        for s in info.get("crop_source", []):
            key = re.sub(r":.*", "", s) if s else "none"
            sources[key] = sources.get(key, 0) + 1
        if prior_source == "dlt":
            t = time.perf_counter()
            prior = diagnostic_dlt_skeleton(k2d, rig)
            dlt_ms.append((time.perf_counter() - t) * 1e3)
        elif prior_source == "fixed" and fixed_prior is not None:
            prior = Skeleton3D(**{**fixed_prior.__dict__, "t_capture_s": float(b.t_capture_s), "seq": int(b.seq)})
    n = len(bundles)
    dv = np.asarray(det_views, dtype=np.float64)
    return {
        "policy": getattr(backend, "policy").mode if hasattr(backend, "policy") else "?",
        "n_bundles": n,
        "stage_ms": {k: latency_summary(v) for k, v in stages.items()},
        "detector_calls_per_bundle_mean": float(dv.mean()),
        "bundles_with_detector": int(np.count_nonzero(dv)),
        "bundles_with_rerun": int(np.count_nonzero(reruns)),
        "prior_assessment_counts": prior_reasons,
        "crop_source_counts": sources,
        "prior_source": prior_source,
        "diagnostic_dlt_ms": latency_summary(dlt_ms) if dlt_ms else None,
    }


def bench_policies(backend, bundles: list[FrameBundle], rig: RigCalibration, policies=("every_frame", "every_n",
                   "on_loss"), *, prior_source: str = "dlt", fixed_prior: Skeleton3D | None = None) -> dict:
    """run_policy for each policy name (the backend's policy object is swapped, models stay loaded)."""
    from .detection_policy import DetectionPolicy, PolicyConfig
    base_cfg = backend.policy.cfg
    out = {"gpu_before": gpu_utilisation(), "policies": {}}
    try:
        for name in policies:
            backend.policy = DetectionPolicy(PolicyConfig(**{**base_cfg.__dict__, "mode": name}))
            out["policies"][name] = run_policy(backend, bundles, rig, prior_source=prior_source,
                                               fixed_prior=fixed_prior)
    finally:
        backend.policy = DetectionPolicy(base_cfg)
    out["gpu_after"] = gpu_utilisation()
    return out
