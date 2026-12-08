"""MPI-INF-3DHP sequence as a FrameBundle source, with its 3D ground truth for evaluation. New file (2026-11-12).

Why: the only other video data (MAMMA) is a two-person close interaction without ground truth; for ~0.7 s most joints
are seen by two of its four cameras. An MPI-INF-3DHP sequence is one person, 14 synchronised calibrated cameras and a
markerless-mocap 3D ground truth, so perception errors can be measured instead of inferred.

Layout   <root>/camera.calibration        "Skeletool Camera Calibration File V1.0": per camera `intrinsic` and
                                          `extrinsic` as 4x4 row-major matrices, `radial 0`, `size 2048 2048`.
         <root>/imageSequence/video_<c>.avi  h264, 2048 x 2048, 25 Hz, one file per camera c (any subset of 0..13).
         <root>/annot.mat                 annot2 {14}: (T, 56) pixels at 2048; annot3 {14}: (T, 84) mm in that
                                          camera's frame; 28 joints (GT_JOINTS), frame t = video frame t.
Convention (checked against the ground truth of data/Seq2, 2026-11-12, not assumed):
         K = intrinsic[:3, :3] (annot3 projected with K reproduces annot2: median 0.003 px);
         X_cam = R X_world + t with [R | t] = extrinsic[:3], t in mm (the world points computed from cameras 0, 2, 5, 7
         agree within 0.02 mm); dataset world: +Y up, right-handed, floor y ~ 0 (toe joints: median y 5-10 mm).
World W  of g1_teleop (contracts.conventions: metres, +Z up, floor z = 0): X_W = A X_world / 1000 with
         A = [[1, 0, 0], [0, 0, -1], [0, 1, 0]] (rotation by +90 deg about X), hence R_w2c = R A^T, t_w2c = t / 1000.
         The horizontal axes are the dataset's (no "forward" meaning; the retargeter takes the heading from the hips).

Mpi3dhpVideoSource (runtime.sources.BundleSource)
  Input    root (default asset mpi3dhp_seq2), cameras (default: every video present, ascending), decode_wh (default
           configs/vision_process.json mpi3dhp.decode_wh), start frame, max_frames.
  Output   BGR8 bundles (C, H, W, 3) read-only, serials "cam<c>", seq = frame index k, t_capture_s = k / 25 s (nominal:
           the dataset's hardware synchronisation is a dataset property, not measured here), dev_timestamps_s =
           decoder timestamps (these files carry a constant +2 frame offset; the last frames of a file come out of
           the decoder flush with timestamp 0 and get the expected value), t_host_rx_s = host time when the views
           were decoded and resized (host_rx_kind "decode_complete"), exposure_us = 1.0 PLACEHOLDER (unknown).
           rig = the calibration above with K scaled to the decode size.
  Failure  missing asset -> AssetMissing / AssetHashMismatch; a camera without calibration or video, non-zero radial
           distortion, unequal sizes / lengths / frame rates, a decode size that changes the aspect ratio or upscales
           -> ValueError; a decode failure before n_frames -> RuntimeError; decoder times that differ between views or
           do not advance by 1 / 25 s per frame (2 ms) -> ValueError. Nothing is skipped silently.
           The start frame is reached with a decoder seek (frame-exact on these files: seeking to frame index 506
           returned the same bytes as decoding sequentially up to frame index 506, 2026-11-12).
load_ground_truth(root)  -> dict(points_w (T, 28, 3) m in W, names, frames, cameras); from annot3 of the first camera
           listed, cross-checked against a second one (ValueError beyond 1 mm).
GT_TO_KEYPOINT           the 12 limb joints that exist in both skeletons. The definitions differ (mocap joint centres
           vs COCO surface keypoints: hips and shoulders by centimetres), so position errors against this ground truth
           contain a definition offset; report them with the per-joint median offset as well.
LICENCE  MPI-INF-3DHP is for non-commercial research only and not redistributable: no frame or video derived from it
           may be published.
Verification: g1_teleop/tests/test_runtime_source_mpi3dhp.py (parser, world convention against the ground truth, bundles,
           seek = sequential decode). Skipped without the data.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Iterator

import numpy as np

from ..assets import asset_entry, asset_path
from ..config import load_config
from ..contracts.camera import CameraCalibration, RigCalibration
from ..contracts.conventions import host_now_s
from ..contracts.messages import FrameBundle
from .sources import BundleSource, _latency

MPI3DHP_FPS = 25.0
MPI3DHP_FULL_WH = (2048, 2048)
DECODER_TIME_TOLERANCE_S = 0.002
FLUSH_FRAMES = 4            # the h264 decoder returns the last frames of a file at flush with timestamp 0 (seen: 2)
EXPOSURE_PLACEHOLDER_US = 1.0
A_W_FROM_DATASET = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])       # +Y up -> +Z up
GT_JOINTS = ("spine3", "spine4", "spine2", "spine", "pelvis", "neck", "head", "head_top", "left_clavicle",
             "left_shoulder", "left_elbow", "left_wrist", "left_hand", "right_clavicle", "right_shoulder",
             "right_elbow", "right_wrist", "right_hand", "left_hip", "left_knee", "left_ankle", "left_foot", "left_toe",
             "right_hip", "right_knee", "right_ankle", "right_foot", "right_toe")
GT_TO_KEYPOINT = {n: n for n in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
                                 "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
                                 "right_ankle")}


def parse_skeletool_calibration(path: str | Path) -> dict[int, dict]:
    """{camera id: {"K" (3, 3), "R" (3, 3), "t_mm" (3,), "size_wh" (w, h), "radial" float}} (dataset world, mm)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("Skeletool Camera Calibration File"):
        raise ValueError(f"{path}: not a Skeletool camera calibration file")
    cams: dict[int, dict] = {}
    cur: dict | None = None
    for line in lines[1:]:
        p = line.split()
        if not p:
            continue
        if p[0] == "name":
            cur = cams.setdefault(int(p[1]), {})
        elif cur is None:
            raise ValueError(f"{path}: {p[0]!r} before the first camera name")
        elif p[0] in ("intrinsic", "extrinsic"):
            m = np.array([float(x) for x in p[1:]], dtype=np.float64)
            if m.size != 16:
                raise ValueError(f"{path}: {p[0]} needs 16 numbers")
            cur[p[0]] = m.reshape(4, 4)
        elif p[0] == "size":
            cur["size_wh"] = (int(float(p[1])), int(float(p[2])))
        elif p[0] == "radial":
            cur["radial"] = float(p[1])
    out = {}
    for c, d in cams.items():
        if not {"intrinsic", "extrinsic", "size_wh"} <= set(d):
            raise ValueError(f"{path}: camera {c} lacks intrinsic / extrinsic / size")
        E = d["extrinsic"]
        out[c] = {"K": d["intrinsic"][:3, :3].copy(), "R": E[:3, :3].copy(), "t_mm": E[:3, 3].copy(),
                  "size_wh": d["size_wh"], "radial": float(d.get("radial", 0.0))}
    return out


def mpi3dhp_rig(cams: dict[int, dict], cam_ids, decode_wh: tuple[int, int], *, source: str = "") -> RigCalibration:
    """contracts RigCalibration in W (module docstring) at the decode size; serials "cam<id>"."""
    out = []
    for c in cam_ids:
        if c not in cams:
            raise ValueError(f"camera {c} is not in the calibration file")
        d = cams[c]
        if d["radial"] != 0.0:
            raise ValueError(f"camera {c}: radial distortion {d['radial']} is not supported (expected 0)")
        w, h = d["size_wh"]
        if not math.isclose(decode_wh[0] / w, decode_wh[1] / h, rel_tol=1e-6):
            raise ValueError("decode size must keep the calibration aspect ratio")
        s = decode_wh[0] / w
        K = np.diag([s, s, 1.0]) @ d["K"]
        out.append(CameraCalibration(f"cam{c}", (int(decode_wh[0]), int(decode_wh[1])), K, np.zeros(5),
                                     d["R"] @ A_W_FROM_DATASET.T, d["t_mm"] / 1000.0))
    rig = RigCalibration(tuple(out), source=source or "mpi3dhp camera.calibration",
                         metadata={"world": "dataset world rotated +90 deg about X (+Z up), metres"})
    rig.validate()
    return rig


def load_ground_truth(root: str | Path | None = None, cameras=(0, 2)) -> dict:
    """annot.mat -> {"points_w": (T, 28, 3) m in W, "names": GT_JOINTS, "frames": (T,), "fps": 25.0}."""
    from scipy.io import loadmat
    root = Path(root) if root is not None else asset_path("mpi3dhp_seq2")
    cams = parse_skeletool_calibration(root / "camera.calibration")
    m = loadmat(str(root / "annot.mat"))
    world = []
    for c in cameras:
        X = np.asarray(m["annot3"][c, 0], dtype=np.float64).reshape(-1, len(GT_JOINTS), 3)
        world.append((X - cams[c]["t_mm"]) @ cams[c]["R"])                     # R^T (X - t), dataset world, mm
    if len(world) > 1 and float(np.max(np.abs(world[0] - world[1]))) > 1.0:
        raise ValueError("annot3 of two cameras disagree by more than 1 mm in the world frame")
    pts = world[0] @ A_W_FROM_DATASET.T / 1000.0
    return {"points_w": pts, "names": GT_JOINTS, "frames": np.asarray(m["frames"]).ravel().astype(np.int64),
            "fps": MPI3DHP_FPS}


class Mpi3dhpVideoSource(BundleSource):
    """Synchronised MPI-INF-3DHP videos -> BGR8 FrameBundles at the decode size (see the module docstring)."""

    kind = "mpi3dhp"
    host_rx_kind = "decode_complete"

    def __init__(self, *, root: str | Path | None = None, cameras=None, decode_wh: tuple[int, int] | None = None,
                 start: int = 0, max_frames: int | None = None) -> None:
        super().__init__()
        import cv2                                          # vision runtime only
        self._cv2 = cv2
        self.asset = None if root is not None else "mpi3dhp_seq2"
        self.root = Path(root) if root is not None else asset_path("mpi3dhp_seq2")
        present = sorted(int(p.stem.split("_")[1]) for p in (self.root / "imageSequence").glob("video_*.avi"))
        self.cam_ids = tuple(int(c) for c in cameras) if cameras is not None else tuple(present)
        if len(self.cam_ids) < 2 or not set(self.cam_ids) <= set(present):
            raise ValueError(f"cameras {self.cam_ids} must be at least two of the videos present {present}")
        self.meta = self._probe_videos()
        wh = tuple(int(v) for v in (decode_wh if decode_wh is not None
                                    else load_config("vision_process")["mpi3dhp"]["decode_wh"]))
        full = MPI3DHP_FULL_WH
        if not math.isclose(wh[0] / full[0], wh[1] / full[1], rel_tol=2e-3) or wh[0] > full[0] or wh[0] < 16:
            raise ValueError(f"decode size {wh} must keep the {full[0]}x{full[1]} aspect ratio and not upscale")
        self.decode_wh = wh
        self.scale = wh[0] / full[0]
        self.rig = mpi3dhp_rig(parse_skeletool_calibration(self.root / "camera.calibration"), self.cam_ids, wh,
                               source=f"{self.root.name}/camera.calibration")
        self.fps = MPI3DHP_FPS
        self.n_available = int(min(m["frame_count"] for m in self.meta.values()))
        self.start = int(start)
        if not 0 <= self.start < self.n_available:
            raise ValueError(f"start {start} outside [0, {self.n_available})")
        n = self.n_available - self.start
        self.n_frames = n if max_frames is None else max(0, min(n, int(max_frames)))
        self._caps: list | None = None
        self._decode_ms: list[float] = []
        self._resize_ms: list[float] = []
        self._pts0: float | None = None

    @property
    def name(self) -> str:
        return f"mpi3dhp_{self.root.name}_{self.decode_wh[0]}x{self.decode_wh[1]}"

    def _path(self, c: int) -> Path:
        return self.root / "imageSequence" / f"video_{c}.avi"

    def _open_caps(self) -> list:
        caps = [self._cv2.VideoCapture(str(self._path(c))) for c in self.cam_ids]
        for c, cap in zip(self.cam_ids, caps):
            if not cap.isOpened():
                for x in caps:
                    x.release()
                raise ValueError(f"cannot open {self._path(c)}")
        return caps

    def _probe_videos(self) -> dict:
        cv2 = self._cv2
        caps = self._open_caps()
        try:
            meta = {}
            for c, cap in zip(self.cam_ids, caps):
                m = {k: float(cap.get(getattr(cv2, f"CAP_PROP_{k.upper()}"))) for k in
                     ("frame_width", "frame_height", "fps", "frame_count")}
                if not math.isclose(m["fps"], MPI3DHP_FPS, abs_tol=0.01):
                    raise ValueError(f"camera {c}: {m['fps']} fps, expected {MPI3DHP_FPS}")
                if (m["frame_width"], m["frame_height"]) != MPI3DHP_FULL_WH:
                    raise ValueError(f"camera {c}: size {m['frame_width']}x{m['frame_height']}, expected 2048x2048")
                meta[c] = m
        finally:
            for x in caps:
                x.release()
        if len({m["frame_count"] for m in meta.values()}) != 1:
            raise ValueError(f"views differ in length: {[m['frame_count'] for m in meta.values()]}")
        return meta

    def _read(self, caps: list, k: int) -> FrameBundle:
        cv2 = self._cv2
        w, h = self.decode_wh
        n = len(self.cam_ids)
        images = np.empty((n, h, w, 3), dtype=np.uint8)
        pts = np.empty(n, dtype=np.float64)
        full = []
        t0 = time.perf_counter()
        for i, (c, cap) in enumerate(zip(self.cam_ids, caps)):
            ok, img = cap.read()
            if not ok or img is None:
                raise RuntimeError(f"camera {c}: decode failed at frame {k} (frame_count {self.n_available})")
            full.append(img)
            pts[i] = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        t1 = time.perf_counter()
        if self._pts0 is None:
            self._pts0 = float(pts[0]) - k / MPI3DHP_FPS         # constant container offset of these files
        expected = self._pts0 + k / MPI3DHP_FPS
        if np.all(pts == 0.0) and k >= self.n_available - FLUSH_FRAMES:
            pts[:] = expected                                # decoder flush: frames delivered without a timestamp
        elif not np.allclose(pts, expected, atol=DECODER_TIME_TOLERANCE_S, rtol=0.0):
            raise ValueError(f"decoder times {pts.tolist()} at frame {k} are not synchronous / not 1/25 s apart")
        for i in range(n):
            if self.scale == 1.0:
                images[i] = full[i]
            else:
                cv2.resize(full[i], (w, h), dst=images[i], interpolation=cv2.INTER_AREA)
        t2 = time.perf_counter()
        self._decode_ms.append((t1 - t0) * 1e3)
        self._resize_ms.append((t2 - t1) * 1e3)
        images.setflags(write=False)
        pts.setflags(write=False)
        mask = np.ones(n, dtype=bool)
        mask.setflags(write=False)
        return FrameBundle(seq=int(k), t_capture_s=k / MPI3DHP_FPS, t_host_rx_s=host_now_s(), images=images,
                           pixel_format="BGR8", valid_cam_mask=mask, dev_timestamps_s=pts,
                           camera_serials=tuple(f"cam{c}" for c in self.cam_ids), exposure_us=EXPOSURE_PLACEHOLDER_US)

    def __iter__(self) -> Iterator[FrameBundle]:
        self._start_pass()
        self._caps = self._open_caps()
        try:
            if self.start:
                for cap in self._caps:
                    cap.set(self._cv2.CAP_PROP_POS_FRAMES, self.start)
            for k in range(self.start, self.start + int(self.n_frames)):
                if self.closed:
                    return
                yield self._read(self._caps, k)
        finally:
            self._release()

    def _release(self) -> None:
        if self._caps is not None:
            for c in self._caps:
                c.release()
            self._caps = None

    def info(self) -> dict:
        out = super().info()
        out.update({"asset": self.asset, "asset_sha256": None if self.asset is None else
                    asset_entry(self.asset).get("sha256"), "root": str(self.root), "cameras": list(self.cam_ids),
                    "recorded_wh": list(MPI3DHP_FULL_WH), "decode_wh": list(self.decode_wh), "scale": self.scale,
                    "start": self.start, "frames_available": self.n_available, "pixel_format": "BGR8",
                    "t_capture_s": "frame index / 25 s (nominal)", "exposure_us": "placeholder 1.0 (unknown)",
                    "world": "dataset world rotated to +Z up, metres (source_mpi3dhp.py)",
                    "licence": "MPI-INF-3DHP: non-commercial research only; never publish frames or videos"})
        return out

    def stats(self) -> dict:
        return {"decode_ms_views": _latency(self._decode_ms), "resize_ms_views": _latency(self._resize_ms),
                "decode_size": list(self.decode_wh), "frames_decoded": len(self._decode_ms)}

    def timing_arrays(self) -> dict[str, np.ndarray]:
        return {"decode_ms": np.asarray(self._decode_ms, dtype=np.float64),
                "resize_ms": np.asarray(self._resize_ms, dtype=np.float64)}

    def close(self) -> None:
        self._release()
        super().close()


__all__ = ["Mpi3dhpVideoSource", "parse_skeletool_calibration", "mpi3dhp_rig", "load_ground_truth", "GT_JOINTS",
           "GT_TO_KEYPOINT", "A_W_FROM_DATASET", "MPI3DHP_FPS"]
