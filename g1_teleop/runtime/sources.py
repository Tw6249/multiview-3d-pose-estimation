"""FrameBundle sources of the vision process (重构方案 §1.3, §2). New file. The MAMMA decoding, its decoder-timestamp
check, the verified calibration convention and the initial-target association reuse tools/replay_mamma_2d.py (ported
there from scripts/local_cpu_offline.py, git 97c45ce + working tree 2026-11-11); the live source drives
camera_rig.capture; the recording source drives camera_rig.recorder.RawReplay.

BundleSource (base class)
  Iterating a source yields contracts FrameBundles in capture order (one pass). Attributes: rig (contracts
  RigCalibration at the bundle image size, camera order = serials = bundle.camera_serials), fps (nominal), serials,
  kind ("mamma" | "raw" | "live"), n_frames (None = unbounded), host_rx_kind / host_rx_comparable (what
  bundle.t_host_rx_s means and whether it is on this process's host_now_s clock, i.e. usable for receive-to-publish
  latency). info() / stats() return JSON-able dicts; close() releases decoders / cameras (idempotent; context manager).

MammaVideoSource   asset mamma_raw: A001..D001.mp4 (3840x2160, 30 Hz) + calibration.yaml (pinhole, zero distortion).
  Input    decode_wh (default configs/vision_process.json mamma.decode_wh) or scale; start frame; max_frames.
  Output   BGR8 bundles (4, H, W, 3) read-only, serials A001..D001, seq = frame index k, t_capture_s = k / 30 s
           (nominal; exposure synchronisation of the four videos is a dataset assumption, not measured),
           dev_timestamps_s = decoder timestamps (s), t_host_rx_s = host time when the four frames were decoded and
           resized (= bundle complete; host_rx_kind "decode_complete"), exposure_us = 1.0 PLACEHOLDER (unknown; the
           FrameBundle contract needs a positive number; nothing downstream reads it).
           rig = replay_mamma_2d.mamma_rig(calibration.yaml, ("wxyz", "c2w", "centre"), decode size): the convention
           determined by reprojection over 8 hypotheses in the perc_2d replay (median 8.14 px vs 295.88 px for the
           next one); K is scaled to the decode size, poses are unchanged.
  Timing   per bundle decode_ms (four FFmpeg decodes through cv2) and resize_ms in stats(); measured by the source,
           outside every stage of the vision process ("decoding of the 4K mp4 measured separately").
  Target   initial_target_prior(backend): the person to follow (replay_mamma_2d --target CAM U V, default the old
           local_cpu_offline target) is associated across views at the first frame with the backend's detector and a
           diagnostic DLT (perception_3d.bench), as replay_mamma_2d does. The result only places the 2D crops of the
           first bundle (the vision process hands it to the pipeline as the prior); none of its points is published.
  Failure  missing asset -> AssetMissing (sha256 mismatch -> AssetHashMismatch); not 30 Hz, unequal sizes, a wrong
           aspect ratio -> ValueError; a decode failure before n_frames -> RuntimeError; a decoder time off k / 30 s by
           more than 2 ms -> ValueError. Nothing is skipped or truncated silently.
  LICENCE  MAMMA is for local non-commercial research only: no frame or video derived from it may be published.
RawRecordingSource camera_rig.recorder.RawReplay (format g1_teleop.raw_bundles v1) + the calibration asset its meta.json
           names (or calibration_asset / rig given by the caller): bit-identical bundles except t_host_rx_s, which is
           restamped to the replay read time by default (host_rx_kind "replay_read_complete"); restamp_host_time=False
           keeps the recorded value (another session's clock: host_rx_comparable False). The calibration sha256 stored
           in meta.json must equal the manifest's and the frame size must equal the calibration's, else ValueError.
LiveCameraSource   HARDWARE, NOT RUN while this package was written (no camera access): camera_rig.capture.HikRig of
           configs/camera_rig.json -> CaptureSession -> LatestBundleQueue (the newest bundles; the oldest is dropped
           and counted, a live consumer never works through a backlog) -> bundles with the camera receive time
           (host_rx_kind "camera_receive"); rig = the calibration asset of the capture's binning
           (calibration_assets_by_binning). Capture-thread or session errors, a frame size other than the
           calibration's, or no bundle for max_idle_s raise RuntimeError in the iterator; close() stops and closes the
           rig. rig_factory lets tests drive the plumbing with a simulated rig (no camera is touched then).
Units / frames / time: FrameBundle contract (pixels; world W of the calibration in metres; seconds; host time =
           contracts.conventions.host_now_s).
Verification: g1_teleop/tests/test_runtime_vision_sources.py (MAMMA bundles validate, match the rig and k / 30 s, the
           convention reprojects; raw recording round trip and calibration checks; live plumbing with a simulated
           rig; the real rig only under @pytest.mark.hardware).
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Iterator

import numpy as np

from ..assets import asset_entry, asset_path
from ..config import load_config
from ..contracts.camera import RigCalibration, load_rig_calibration_json
from ..contracts.conventions import host_now_s
from ..contracts.keypoints import NUM_KEYPOINTS
from ..contracts.messages import FrameBundle, Keypoints2D, Skeleton3D

MAMMA_CAMS = ("A001", "B001", "C001", "D001")
MAMMA_FPS = 30.0
MAMMA_FULL_WH = (3840, 2160)
MAMMA_CONVENTION = ("wxyz", "c2w", "centre")      # determined by reprojection (perc_2d, tools/replay_mamma_2d.py)
MAMMA_EXPOSURE_PLACEHOLDER_US = 1.0
DECODER_TIME_TOLERANCE_S = 0.002                    # replay_mamma_2d: decoder times within 2 ms of k / 30 s
HOST_RX_COMPARABLE = ("decode_complete", "replay_read_complete", "camera_receive")


def _latency(values) -> dict:
    from ..eval.metrics import latency_summary
    return latency_summary(values)


class BundleSource:
    """Base class: see the module docstring."""

    kind = "base"
    host_rx_kind = "unknown"

    def __init__(self) -> None:
        self.rig: RigCalibration | None = None
        self.fps: float = math.nan
        self.n_frames: int | None = None
        self.closed = False
        self._iterated = False

    @property
    def serials(self) -> tuple[str, ...]:
        return tuple(self.rig.serials)

    @property
    def host_rx_comparable(self) -> bool:
        return self.host_rx_kind in HOST_RX_COMPARABLE

    @property
    def name(self) -> str:
        return self.kind

    def _start_pass(self) -> None:
        if self.closed:
            raise RuntimeError(f"{self.name} source is closed")
        if self._iterated:
            raise RuntimeError(f"{self.name} source can be iterated once (create a new source to replay again)")
        self._iterated = True

    def __iter__(self) -> Iterator[FrameBundle]:
        raise NotImplementedError

    def info(self) -> dict:
        return {"kind": self.kind, "name": self.name, "fps_nominal": self.fps, "n_frames": self.n_frames,
                "serials": list(self.serials), "rig_source": None if self.rig is None else self.rig.source,
                "image_size_wh": None if self.rig is None else list(self.rig.cameras[0].image_size_wh),
                "host_rx_kind": self.host_rx_kind, "host_rx_comparable": self.host_rx_comparable}

    def stats(self) -> dict:
        return {}

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---- MAMMA videos -----------------------------------------------------------------------------------------------------
class MammaVideoSource(BundleSource):
    """Four synchronised MAMMA videos -> BGR8 FrameBundles at the decode size (see the module docstring)."""

    kind = "mamma"
    host_rx_kind = "decode_complete"

    def __init__(self, *, decode_wh: tuple[int, int] | None = None, scale: float | None = None, start: int = 0,
                 max_frames: int | None = None, root: str | Path | None = None) -> None:
        super().__init__()
        import cv2                                          # vision runtime only
        from ..tools.replay_mamma_2d import load_mamma_yaml, mamma_rig
        self._cv2 = cv2
        self.root = Path(root) if root is not None else asset_path("mamma_raw")
        self.cams_yaml = load_mamma_yaml(self.root / "calibration.yaml")
        self.meta = self._probe_videos()
        full = (int(self.meta["A001"]["frame_width"]), int(self.meta["A001"]["frame_height"]))
        if decode_wh is not None and scale is not None:
            raise ValueError("give decode_wh or scale, not both")
        if scale is not None:
            if not (math.isfinite(float(scale)) and 0.0 < float(scale) <= 1.0):
                raise ValueError("scale must be in (0, 1]")
            wh = (int(round(full[0] * float(scale))), int(round(full[1] * float(scale))))
        elif decode_wh is not None:
            wh = (int(decode_wh[0]), int(decode_wh[1]))
        else:
            wh = tuple(int(v) for v in load_config("vision_process")["mamma"]["decode_wh"])
        if not math.isclose(wh[0] / full[0], wh[1] / full[1], rel_tol=2e-3) or wh[0] > full[0] or wh[0] < 16:
            raise ValueError(f"decode size {wh} must keep the {full[0]}x{full[1]} aspect ratio and not upscale")
        self.full_wh = full
        self.decode_wh = wh
        self.scale = wh[0] / full[0]
        self.rig = mamma_rig(self.cams_yaml, MAMMA_CONVENTION, wh)
        self.fps = MAMMA_FPS
        self.n_available = int(min(m["frame_count"] for m in self.meta.values()))
        self.start = int(start)
        if not 0 <= self.start < self.n_available:
            raise ValueError(f"start {start} outside [0, {self.n_available})")
        n = self.n_available - self.start
        self.n_frames = n if max_frames is None else max(0, min(n, int(max_frames)))
        self._caps: list | None = None
        self._decode_ms: list[float] = []
        self._resize_ms: list[float] = []
        self._scratch: list[np.ndarray] | None = None

    @property
    def name(self) -> str:
        return f"mamma_{self.decode_wh[0]}x{self.decode_wh[1]}"

    # -- decoding --------------------------------------------------------------------------------------------------
    def _open_caps(self) -> list:
        caps = [self._cv2.VideoCapture(str(self.root / f"{n}.mp4")) for n in MAMMA_CAMS]
        for n, cap in zip(MAMMA_CAMS, caps):
            if not cap.isOpened():
                for c in caps:
                    c.release()
                raise ValueError(f"{n}: cannot open {self.root / (n + '.mp4')}")
        return caps

    def _probe_videos(self) -> dict:
        cv2 = self._cv2
        caps = self._open_caps()
        try:
            meta = {}
            for n, cap in zip(MAMMA_CAMS, caps):
                m = {k: float(cap.get(getattr(cv2, f"CAP_PROP_{k.upper()}"))) for k in
                     ("frame_width", "frame_height", "fps", "frame_count")}
                if not math.isclose(m["fps"], MAMMA_FPS, abs_tol=0.01):
                    raise ValueError(f"{n}: {m['fps']} fps, expected {MAMMA_FPS}")
                meta[n] = m
        finally:
            for c in caps:
                c.release()
        sizes = {(m["frame_width"], m["frame_height"]) for m in meta.values()}
        if len(sizes) != 1:
            raise ValueError(f"MAMMA views differ in size: {sizes}")
        counts = {m["frame_count"] for m in meta.values()}
        if len(counts) != 1:
            raise ValueError(f"MAMMA views differ in length: {sorted(counts)} frames")
        return meta

    def _read(self, caps: list, k: int, *, keep: bool = True) -> FrameBundle | None:
        """Decode frame k of every view (the next frame of each capture). keep=False only advances (frame skip)."""
        cv2 = self._cv2
        w, h = self.decode_wh
        full_w, full_h = self.full_wh
        if self._scratch is None and self.scale != 1.0:
            self._scratch = [np.empty((full_h, full_w, 3), dtype=np.uint8) for _ in MAMMA_CAMS]
        images = np.empty((len(MAMMA_CAMS), h, w, 3), dtype=np.uint8) if keep else None
        pts = np.empty(len(MAMMA_CAMS), dtype=np.float64)
        t0 = time.perf_counter()
        for i, (n, cap) in enumerate(zip(MAMMA_CAMS, caps)):
            target = None if not keep else (images[i] if self.scale == 1.0 else self._scratch[i])
            ok, img = cap.read(target) if target is not None else cap.read()
            if not ok or img is None:
                raise RuntimeError(f"MAMMA {n}: decode failed at frame {k} (frame_count {self.n_available})")
            if target is not None and not np.shares_memory(img, target):
                target[...] = img                          # decoder returned a new buffer: copy (never a stale frame)
            pts[i] = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        t1 = time.perf_counter()
        if not np.allclose(pts, k / MAMMA_FPS, atol=DECODER_TIME_TOLERANCE_S, rtol=0.0):
            raise ValueError(f"MAMMA decoder times {pts.tolist()} at frame {k} differ from {k / MAMMA_FPS:.4f} s "
                             f"by more than {DECODER_TIME_TOLERANCE_S * 1e3:.0f} ms")
        if not keep:
            return None
        if self.scale != 1.0:
            for i in range(len(MAMMA_CAMS)):
                cv2.resize(self._scratch[i], (w, h), dst=images[i], interpolation=cv2.INTER_AREA)
        t2 = time.perf_counter()
        self._decode_ms.append((t1 - t0) * 1e3)
        self._resize_ms.append((t2 - t1) * 1e3)
        images.setflags(write=False)
        pts.setflags(write=False)
        mask = np.ones(len(MAMMA_CAMS), dtype=bool)
        mask.setflags(write=False)
        return FrameBundle(seq=int(k), t_capture_s=k / MAMMA_FPS, t_host_rx_s=host_now_s(), images=images,
                           pixel_format="BGR8", valid_cam_mask=mask, dev_timestamps_s=pts,
                           camera_serials=MAMMA_CAMS, exposure_us=MAMMA_EXPOSURE_PLACEHOLDER_US)

    def __iter__(self) -> Iterator[FrameBundle]:
        self._start_pass()
        self._caps = self._open_caps()
        try:
            for k in range(self.start):
                self._read(self._caps, k, keep=False)
            for k in range(self.start, self.start + int(self.n_frames)):
                if self.closed:
                    return
                yield self._read(self._caps, k)
        finally:
            self._release()

    def first_bundle(self) -> FrameBundle:
        """The bundle of frame `start`, decoded with separate captures (does not consume the iteration)."""
        caps = self._open_caps()
        n_dec, n_res = len(self._decode_ms), len(self._resize_ms)
        try:
            for k in range(self.start):
                self._read(caps, k, keep=False)
            b = self._read(caps, self.start)
        finally:
            for c in caps:
                c.release()
            del self._decode_ms[n_dec:], self._resize_ms[n_res:]     # not part of the replay's decode statistics
        return b

    def initial_target_prior(self, backend, target=None) -> tuple[Skeleton3D, dict]:
        """(prior Skeleton3D for the first bundle's crops, association info). target = (camera, u, v) with the pixel
        at the RECORDED 3840x2160 size (default configs/vision_process.json mamma.target). Uses the backend's detector
        and keypoints_from_boxes (3A / 3B). RuntimeError if the target view has no detection or no association with
        >= 8 joints exists. The prior is a diagnostic DLT used only to place crops; it is never published."""
        from ..perception_3d import bench
        from ..tools.replay_mamma_2d import best_association, candidates_with_keypoints
        cam, u_full, v_full = target if target is not None else load_config("vision_process")["mamma"]["target"]
        if cam not in MAMMA_CAMS:
            raise ValueError(f"target camera {cam!r} not in {MAMMA_CAMS}")
        b = self.first_bundle()
        imgs = [np.ascontiguousarray(b.images[i]) for i in range(len(MAMMA_CAMS))]
        cands = candidates_with_keypoints(backend, imgs, self.decode_wh)
        tcam = MAMMA_CAMS.index(cam)
        tu, tv = float(u_full) * self.scale, float(v_full) * self.scale
        boxes_t = cands[tcam][0]
        if len(boxes_t) == 0:
            raise RuntimeError(f"no person detected in {cam} at frame {self.start}")
        centres = 0.5 * (boxes_t[:, :2] + boxes_t[:, 2:4])
        inside = (boxes_t[:, 0] <= tu) & (tu <= boxes_t[:, 2]) & (boxes_t[:, 1] <= tv) & (tv <= boxes_t[:, 3])
        d = np.linalg.norm(centres - np.array([tu, tv]), axis=1) + np.where(inside, 0.0, 1e6)
        tidx = int(np.argmin(d))
        err, n_joints, combo = best_association(self.rig, cands, fixed_view=tcam, fixed_idx=tidx)
        if combo is None or not math.isfinite(err):
            raise RuntimeError(f"no cross-view association of the target at frame {self.start}")
        uvc0 = np.zeros((len(MAMMA_CAMS), NUM_KEYPOINTS, 3))
        for i, c in enumerate(combo):
            if c is not None:
                uvc0[i] = cands[i][1][c]
        prior = bench.diagnostic_dlt_skeleton(Keypoints2D(int(b.seq), float(b.t_capture_s), uvc0, MAMMA_CAMS,
                                                          "association"), self.rig)
        info = {"target": [cam, float(u_full), float(v_full)], "target_px_at_decode_size": [tu, tv],
                "target_candidate": tidx, "inside_box": bool(inside[tidx]),
                "candidates_per_view": [int(len(c[0])) for c in cands],
                "combo": [None if c is None else int(c) for c in combo], "median_reproj_px": float(err),
                "joints": int(n_joints), "prior_tracking_state": prior.tracking_state,
                "prior_valid_points": int(np.count_nonzero(prior.valid)), "prior_backend": prior.backend,
                "method": "detector candidates per view + fixed-box pose; association with the target candidate fixed "
                          "minimising the diagnostic-DLT body reprojection (tools/replay_mamma_2d.py); the DLT "
                          "skeleton only places the first bundle's crops"}
        return prior, info

    def _release(self) -> None:
        if self._caps is not None:
            for c in self._caps:
                c.release()
            self._caps = None

    def info(self) -> dict:
        out = super().info()
        out.update({"asset": "mamma_raw", "asset_sha256": asset_entry("mamma_raw").get("sha256"),
                    "recorded_wh": list(self.full_wh), "decode_wh": list(self.decode_wh), "scale": self.scale,
                    "start": self.start, "frames_available": self.n_available, "calibration_convention":
                    list(MAMMA_CONVENTION), "pixel_format": "BGR8", "t_capture_s": "frame index / 30 s (nominal)",
                    "exposure_us": "placeholder 1.0 (unknown)", "decoder_meta": self.meta,
                    "licence": "MAMMA: non-commercial local research only; never publish frames or videos"})
        return out

    def stats(self) -> dict:
        return {"decode_ms_4_views": _latency(self._decode_ms), "resize_ms_4_views": _latency(self._resize_ms),
                "decode_size": list(self.decode_wh), "frames_decoded": len(self._decode_ms)}

    def timing_arrays(self) -> dict[str, np.ndarray]:
        return {"decode_ms": np.asarray(self._decode_ms, dtype=np.float64),
                "resize_ms": np.asarray(self._resize_ms, dtype=np.float64)}

    def close(self) -> None:
        self._release()
        super().close()


# ---- raw recordings ---------------------------------------------------------------------------------------------------
class RawRecordingSource(BundleSource):
    """camera_rig.recorder raw recording + its calibration asset (see the module docstring)."""

    kind = "raw"

    def __init__(self, path: str | Path, *, calibration_asset: str | None = None, rig: RigCalibration | None = None,
                 start: int = 0, stop: int | None = None, realtime: bool = False, speed: float = 1.0,
                 restamp_host_time: bool = True) -> None:
        super().__init__()
        from ..camera_rig.recorder import RawReplay
        self.path = Path(path)
        self.replay = RawReplay(self.path)
        meta = self.replay.meta
        cal = meta.get("calibration") or {}
        self.calibration_check: dict = {"recorded_asset": cal.get("asset"), "recorded_sha256": cal.get("sha256")}
        if rig is None:
            name = calibration_asset or cal.get("asset")
            if not name:
                raise ValueError(f"{self.path}: the recording names no calibration asset; pass calibration_asset")
            manifest_sha = asset_entry(name).get("sha256")
            if name == cal.get("asset") and cal.get("sha256") and manifest_sha and cal["sha256"] != manifest_sha:
                raise ValueError(f"{self.path}: recorded with calibration {name} sha256 {cal['sha256'][:12]}..., the "
                                 f"manifest now pins {manifest_sha[:12]}...: another calibration (re-check the rig)")
            rig = load_rig_calibration_json(asset_path(name), serial_order=self.replay.camera_serials)
            self.calibration_check.update(used_asset=name, manifest_sha256=manifest_sha,
                                          differs_from_recording=bool(cal.get("asset") and name != cal.get("asset")))
        else:
            rig = rig.subset(self.replay.camera_serials)
            self.calibration_check.update(used_asset=None, rig_source=rig.source)
        shape = self.replay.image_shape
        for c in rig.cameras:
            if tuple(c.image_size_wh) != (int(shape[1]), int(shape[0])):
                raise ValueError(f"{c.serial}: recording frames are {shape[1]}x{shape[0]} but the calibration is for "
                                 f"{c.image_size_wh[0]}x{c.image_size_wh[1]}")
        self.rig = rig
        self.fps = float(meta.get("fps", math.nan))
        self.start, self.stop = int(start), stop
        n = len(self.replay)
        self.n_frames = len(range(n)[self.start:stop])
        self.realtime, self.speed = bool(realtime), float(speed)
        self.restamp_host_time = bool(restamp_host_time)
        self.host_rx_kind = "replay_read_complete" if self.restamp_host_time else "recorded"
        self._read_ms: list[float] = []

    @property
    def name(self) -> str:
        return f"raw_{self.path.name}"

    def __iter__(self) -> Iterator[FrameBundle]:
        self._start_pass()
        it = self.replay.bundles(realtime=self.realtime, speed=self.speed, start=self.start, stop=self.stop,
                                 restamp_host_time=self.restamp_host_time)
        while not self.closed:
            t0 = time.perf_counter()
            try:
                b = next(it)
            except StopIteration:
                return
            self._read_ms.append((time.perf_counter() - t0) * 1e3)
            yield b

    def info(self) -> dict:
        out = super().info()
        m = self.replay.meta
        out.update({"path": str(self.path), "pixel_format": self.replay.pixel_format, "recording_status": m.get("status"),
                    "recorded_bundles": len(self.replay), "dropped_bundles": len(self.replay.dropped),
                    "replay_stats": dict(self.replay.stats), "calibration": self.calibration_check,
                    "trigger_mode": m.get("trigger_mode"), "binning": m.get("binning"),
                    "exposure_us": m.get("exposure_us"), "start": self.start, "stop": self.stop})
        return out

    def stats(self) -> dict:
        return {"read_ms": _latency(self._read_ms), "frames_read": len(self._read_ms)}

    def timing_arrays(self) -> dict[str, np.ndarray]:
        return {"read_ms": np.asarray(self._read_ms, dtype=np.float64)}


# ---- live cameras (hardware) ------------------------------------------------------------------------------------------
class LiveCameraSource(BundleSource):
    """HARDWARE: the four-camera rig through camera_rig.capture (see the module docstring). Not run in development."""

    kind = "live"
    host_rx_kind = "camera_receive"

    def __init__(self, capture_cfg=None, *, rig: RigCalibration | None = None, queue_len: int | None = None,
                 get_timeout_s: float = 0.5, max_idle_s: float = 5.0, rig_factory=None) -> None:
        super().__init__()
        from ..camera_rig.capture import HikRig, load_capture_config
        self.cfg = capture_cfg if capture_cfg is not None else load_capture_config()
        if rig is None:
            if not self.cfg.calibration_asset:
                raise ValueError(f"configs/camera_rig.json names no calibration asset for binning {self.cfg.binning}")
            rig = load_rig_calibration_json(asset_path(self.cfg.calibration_asset), serial_order=self.cfg.serials)
        else:
            rig = rig.subset(self.cfg.serials)
        self.rig = rig
        self._check_shape(tuple(self.cfg.image_shape))
        self.fps = float(self.cfg.fps)
        self.n_frames = None
        self.queue_len = int(queue_len if queue_len is not None else self.cfg.consumer_queue_len)
        self.get_timeout_s = float(get_timeout_s)
        self.max_idle_s = float(max_idle_s)
        self._factory = rig_factory if rig_factory is not None else HikRig
        self.hw = None
        self.session = None
        self.queue = None
        self.report: dict | None = None

    def _check_shape(self, shape: tuple[int, ...]) -> None:
        for c in self.rig.cameras:
            if tuple(c.image_size_wh) != (int(shape[1]), int(shape[0])):
                raise ValueError(f"{c.serial}: capture frames {shape[1]}x{shape[0]} but the calibration is for "
                                 f"{c.image_size_wh[0]}x{c.image_size_wh[1]} (binning mismatch)")

    def open(self) -> None:
        """Open the cameras and start the capture (HARDWARE unless rig_factory is a simulator)."""
        from ..camera_rig.capture import LatestBundleQueue
        if self.hw is not None:
            return
        hw = self._factory(self.cfg)
        hw.open()
        self.hw = hw
        try:
            self._check_shape(tuple(hw.image_shape))
            self.queue = LatestBundleQueue(maxlen=self.queue_len)
            self.session = hw.start(sinks=[self.queue])
        except BaseException:
            self.close()
            raise

    def _errors(self) -> list[str]:
        errs = list(getattr(self.hw, "thread_errors", []) or [])
        if self.session is not None and getattr(self.session, "error", None):
            errs.append(str(self.session.error))
        return errs

    def __iter__(self) -> Iterator[FrameBundle]:
        self._start_pass()
        self.open()
        t_last = host_now_s()
        while not self.closed:
            b = self.queue.get(timeout=self.get_timeout_s)
            errs = self._errors()
            if errs:
                raise RuntimeError(f"live capture failed: {errs}")
            if b is None:
                if self.closed:
                    return
                if host_now_s() - t_last > self.max_idle_s:
                    raise RuntimeError(f"no camera bundle for {self.max_idle_s} s")
                continue
            t_last = host_now_s()
            yield b

    def info(self) -> dict:
        out = super().info()
        out.update({"trigger_mode": self.cfg.trigger_mode, "binning": self.cfg.binning, "fps": self.cfg.fps,
                    "exposure_us": self.cfg.exposure_us, "calibration_asset": self.cfg.calibration_asset,
                    "queue_len": self.queue_len, "hardware": True})
        return out

    def stats(self) -> dict:
        return {"queue": None if self.queue is None else self.queue.stats(), "rig_report": self.report}

    def close(self) -> None:
        if self.closed:
            return
        super().close()
        if self.queue is not None:
            self.queue.close()
        if self.hw is not None:
            try:
                self.hw.stop()
            finally:
                try:
                    self.report = self.hw.report()
                except Exception as e:  # noqa: BLE001 - a report failure must not hide the close
                    self.report = {"error": repr(e)}
                self.hw.close()


# ---- synthetic source + simulated 2D backend (TESTS / SMOKE RUNS ONLY) ------------------------------------------------
class SyntheticHumanSource(BundleSource):
    """TESTS / SMOKE ONLY. A synthetic rig (perception_3d.synthetic.circular_rig) and a synthetic human
    (synthesize_human_27_pose): `poses` (T, 27, 3) world W metres, or a default sequence (standing 1.2 s, then a slow
    sway and a left-arm raise). Images are blank Mono8 frames: nothing here can be perceived; the matching
    SyntheticKeypointBackend projects the TRUE pose instead (simulated 2D). truth[seq] holds the pose of each bundle.
    t_capture_s = t0 + k / fps; t_host_rx_s = host time when the bundle was produced (host_rx_kind "synthetic")."""

    kind = "synthetic"
    host_rx_kind = "synthetic"

    def __init__(self, n_frames: int = 90, *, fps: float = 30.0, poses: np.ndarray | None = None, t0_s: float = 100.0,
                 rig: RigCalibration | None = None, image_wh: tuple[int, int] = (812, 620)) -> None:
        super().__init__()
        from ..perception_3d.synthetic import circular_rig
        self.rig = rig if rig is not None else circular_rig(image_size_wh=image_wh)
        self.fps = float(fps)
        self.t0_s = float(t0_s)
        self.poses = np.asarray(poses, dtype=np.float64) if poses is not None else default_synthetic_motion(n_frames, fps)
        if self.poses.ndim != 3 or self.poses.shape[1:] != (NUM_KEYPOINTS, 3):
            raise ValueError("poses must be (T, 27, 3)")
        self.n_frames = int(self.poses.shape[0])
        self.truth: dict[int, np.ndarray] = {k: self.poses[k] for k in range(self.n_frames)}

    @property
    def host_rx_comparable(self) -> bool:
        return True

    def __iter__(self) -> Iterator[FrameBundle]:
        self._start_pass()
        n = len(self.rig.serials)
        w, h = self.rig.cameras[0].image_size_wh
        images = np.zeros((n, h, w), dtype=np.uint8)
        images.setflags(write=False)
        mask = np.ones(n, dtype=bool)
        for k in range(self.n_frames):
            if self.closed:
                return
            t = self.t0_s + k / self.fps
            yield FrameBundle(seq=k, t_capture_s=t, t_host_rx_s=host_now_s(), images=images, pixel_format="Mono8",
                              valid_cam_mask=mask, dev_timestamps_s=np.full(n, t), camera_serials=self.rig.serials,
                              exposure_us=2000.0)

    def info(self) -> dict:
        out = super().info()
        out.update({"synthetic": True, "note": "simulated input: never a perception result"})
        return out


def default_synthetic_motion(n_frames: int, fps: float) -> np.ndarray:
    """Standing for 1.2 s (operator calibration needs >= 0.5 s of standing samples), then a 0.4 Hz lateral sway of
    4 cm and a left-arm raise to horizontal over 1 s (synthetic geometry)."""
    from ..perception_3d.synthetic import synthesize_human_27_pose
    out = np.empty((int(n_frames), NUM_KEYPOINTS, 3))
    for k in range(int(n_frames)):
        t = k / float(fps)
        m = max(0.0, t - 1.2)
        a = min(1.0, m / 1.0)
        arm = np.array([0.05 + 0.2 * a, 0.15 + 0.85 * a, -0.98 * (1.0 - a)])
        out[k] = synthesize_human_27_pose(root_xy_m=np.array([0.0, 0.04 * math.sin(2 * math.pi * 0.4 * m)]),
                                          l_arm_dir=arm)
    return out


class SyntheticKeypointBackend:
    """TESTS / SMOKE ONLY: Keypoint2DBackend that PROJECTS the true synthetic pose of each bundle (simulated 2D, not
    perception). simulated = True makes VisionProcess publish source "synthetic". `drop` maps seq -> "all" (person
    invisible: confidence 0 everywhere) or a set of keypoint names visible in only the first camera (under-supported
    joints). Records every prior it receives (priors)."""

    name = "synthetic_2d"
    simulated = True

    def __init__(self, truth: dict[int, np.ndarray], *, noise_px: float = 0.5, confidence: float = 0.9,
                 seed: int = 0, drop: dict | None = None) -> None:
        self.truth = truth
        self.noise_px = float(noise_px)
        self.confidence = float(confidence)
        self.seed = int(seed)
        self.drop = dict(drop or {})
        self.priors: list = []
        self.calls = 0
        self.last_info: dict = {}
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def infer(self, bundle: FrameBundle, rig: RigCalibration, prior) -> Keypoints2D:
        from ..contracts.keypoints import KP
        from ..perception_3d.synthetic import keypoints2d_from_points
        self.calls += 1
        self.priors.append(prior)
        t0 = time.perf_counter()
        k2d = keypoints2d_from_points(self.truth[int(bundle.seq)], rig, serials=bundle.camera_serials,
                                      confidence=self.confidence, noise_px=self.noise_px, rng=self.rng,
                                      seq=int(bundle.seq), t_capture_s=float(bundle.t_capture_s), backend=self.name)
        uvc = np.array(k2d.uvc, copy=True)
        d = self.drop.get(int(bundle.seq))
        if d == "all":
            uvc[:, :, 2] = 0.0
            uvc[:, :, :2] = np.nan
        elif d:
            idx = [KP[n] for n in d]
            uvc[1:, idx, 2] = 0.0
            uvc[1:, idx, :2] = np.nan
        self.last_info = {"detector_calls": 0, "crop_source": ["synthetic"] * bundle.n_cams,
                          "reasons": ["simulated"] * bundle.n_cams}
        return Keypoints2D(seq=k2d.seq, t_capture_s=k2d.t_capture_s, uvc=uvc, camera_serials=k2d.camera_serials,
                           backend=self.name, stage_ms={"pose": (time.perf_counter() - t0) * 1e3})
