"""3D perception pipeline (implements perception_3d.interfaces.Perception3D; 重构方案 §3.2-3.3).

New module (assembles the ported triangulation / temporal_filter / gate; the old wiring lived inline in
scripts/hik_realtime_stream.py vision_ik_worker).

process(bundle: FrameBundle) -> Skeleton3D
    bundle.validate(); every serial must be in the rig and every camera's image size must equal its calibration's
    image_size_wh (a 812x620 calibration is not valid for 1624x1240 frames: ValueError). If >= 2 views are valid the
    2D backend runs: k2d = backend.infer(bundle, rig.subset(serials), prior = previous Skeleton3D); the backend's
    serial order and capture time must equal the bundle's (ValueError otherwise) and the confidence of every view
    with valid_cam_mask False is forced to 0 (a stale view never contributes). With < 2 valid views the backend is
    skipped and the chain continues with empty keypoints (filter holds expire, the gate reports LOST).
process_keypoints(k2d: Keypoints2D, *, t_host_rx_s=nan) -> Skeleton3D
    The same chain from given 2D keypoints (replay, A/B tests): triangulate (undistort with the rig's K / dist) ->
    temporal filter -> plausibility gate.
Output  Skeleton3D: points_m / valid = filter output (as measured or held <= max_hold_s, never invented);
        n_views / reproj_px = this bundle's triangulation for points measured now, 0 / NaN for held points;
        tracking_state = gate label (rejected frames come out DEGRADED or LOST with the points as measured);
        filtered = filter mode; backend = k2d.backend; t_capture_s = bundle capture time (no fixed-lag delay here);
        t_host_rx_s = bundle.t_host_rx_s (process) or the caller's value (process_keypoints, NaN if not given);
        t_host_done_s = host_now_s() when finished; stage_ms = backend / 2d_<sub-step> / undistort /
        triangulate_kernel / triangulate / filter / gate / total wall times (ms, host clock).
Diagnostics of the last frame: last_k2d, last_triangulation, last_filter, last_gate (GateResult: reasons, streak
counter consecutive_not_ok / not_ok_for_s for the 重构方案 §5.3 "5 consecutive degraded frames" rule).
Units / frames / time: metres, world W; capture time = camera PTP s (strictly increasing, else ValueError);
host time = contracts.conventions.host_now_s (CLOCK_MONOTONIC).
Failure behaviour: contract violations raise ValueError; nothing is extrapolated, clamped or filled in.
Verified by g1_teleop/tests/test_perc_core_pipeline.py (process_keypoints end to end on live-log skeletons projected
into the real rig, Skeleton3D.validate() on every frame, bundle path with a stub backend, stale views ignored,
image-size mismatch rejected, protocol conformance).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..config import load_config
from ..contracts.camera import RigCalibration
from ..contracts.conventions import host_now_s
from ..contracts.keypoints import NUM_KEYPOINTS
from ..contracts.messages import FrameBundle, Keypoints2D, Skeleton3D
from .gate import GateResult, HumanFrameGate
from .interfaces import Keypoint2DBackend
from .temporal_filter import FilterResult, TemporalFilter3D
from .triangulation import MultiViewTriangulator, TriangulationResult, check_section

PIPELINE_KEYS = ("validate_inputs", "check_image_size")
TOP_KEYS = ("schema_version", "triangulation", "temporal_filter", "gate", "pipeline")


def load_perception_config() -> dict:
    return load_config("perception_3d")


class Perception3DPipeline:
    """backend (Keypoint2DBackend or None for keypoint-only use) -> triangulation -> filter -> gate."""

    def __init__(self, backend: Keypoint2DBackend | None, rig: RigCalibration, cfg: dict | None = None) -> None:
        c = load_perception_config() if cfg is None else cfg
        check_section(c, TOP_KEYS, "<top level>")
        pc = dict(c["pipeline"])
        check_section(pc, PIPELINE_KEYS, "pipeline")
        rig.validate()
        self.backend = backend
        self.rig = rig
        self.validate_inputs = bool(pc["validate_inputs"])
        self.check_image_size = bool(pc["check_image_size"])
        self.triangulator = MultiViewTriangulator(c["triangulation"])
        self.filter = TemporalFilter3D(c["temporal_filter"])
        self.gate = HumanFrameGate(c["gate"])
        self._subset_cache: tuple[tuple[str, ...], RigCalibration] | None = None
        self.reset()

    @property
    def filter_mode(self) -> str:
        return self.filter.mode

    def reset(self) -> None:
        self.triangulator.reset()
        self.filter.reset()
        self.gate.reset()
        if self.backend is not None:
            self.backend.reset()
        self.last_skeleton: Skeleton3D | None = None
        self.last_k2d: Keypoints2D | None = None
        self.last_triangulation: TriangulationResult | None = None
        self.last_filter: FilterResult | None = None
        self.last_gate: GateResult | None = None

    def _rig_view(self, serials: tuple[str, ...]) -> RigCalibration:
        if self._subset_cache is not None and self._subset_cache[0] == serials:
            return self._subset_cache[1]
        try:
            view = self.rig.subset(serials)
        except KeyError as e:
            raise ValueError(f"camera {e.args[0]!r} is not in the rig {self.rig.serials}") from None
        self._subset_cache = (serials, view)
        return view

    def _check_image_size(self, bundle: FrameBundle, view: RigCalibration) -> None:
        h, w = int(bundle.images.shape[1]), int(bundle.images.shape[2])
        for cam in view.cameras:
            if tuple(cam.image_size_wh) != (w, h):
                raise ValueError(f"{cam.serial}: frames are {w}x{h} but the calibration is for "
                                 f"{cam.image_size_wh[0]}x{cam.image_size_wh[1]} (binning / scaling mismatch)")

    def process(self, bundle: FrameBundle) -> Skeleton3D:
        t_start = host_now_s()
        if self.backend is None:
            raise ValueError("process(bundle) needs a 2D backend; use process_keypoints() for given keypoints")
        if self.validate_inputs:
            bundle.validate()
        serials = tuple(bundle.camera_serials)
        view = self._rig_view(serials)
        if self.check_image_size:
            self._check_image_size(bundle, view)
        valid_cams = np.asarray(bundle.valid_cam_mask, dtype=bool)
        stage: dict[str, float] = {}
        t0 = time.perf_counter()
        if bundle.bundle_valid:
            k2d = self.backend.infer(bundle, view, self.last_skeleton)
            stage["backend"] = (time.perf_counter() - t0) * 1e3
            if tuple(k2d.camera_serials) != serials:
                raise ValueError(f"backend returned cameras {k2d.camera_serials}, bundle has {serials}")
            if float(k2d.t_capture_s) != float(bundle.t_capture_s) or int(k2d.seq) != int(bundle.seq):
                raise ValueError("backend changed the bundle's seq / capture time")
            for name, ms in dict(k2d.stage_ms).items():
                stage[f"2d_{name}"] = float(ms)
            uvc = np.array(k2d.uvc, dtype=np.float64, copy=True)
            uvc[~valid_cams, :, 2] = 0.0
            k2d = Keypoints2D(seq=k2d.seq, t_capture_s=k2d.t_capture_s, uvc=uvc, camera_serials=serials,
                              backend=k2d.backend, boxes_xyxy=k2d.boxes_xyxy, stage_ms=dict(k2d.stage_ms))
        else:
            stage["backend"] = 0.0
            name = str(getattr(self.backend, "name", "unknown"))
            k2d = Keypoints2D(seq=int(bundle.seq), t_capture_s=float(bundle.t_capture_s),
                              uvc=np.zeros((len(serials), NUM_KEYPOINTS, 3)), camera_serials=serials, backend=name)
        return self._chain(k2d, view, float(bundle.t_host_rx_s), t_start, stage)

    def process_keypoints(self, k2d: Keypoints2D, *, t_host_rx_s: float = math.nan) -> Skeleton3D:
        t_start = host_now_s()
        view = self._rig_view(tuple(k2d.camera_serials))
        return self._chain(k2d, view, float(t_host_rx_s), t_start, {})

    def _chain(self, k2d: Keypoints2D, view: RigCalibration, t_host_rx_s: float, t_start: float,
               stage: dict[str, float]) -> Skeleton3D:
        if self.validate_inputs:
            k2d.validate()
        t0 = time.perf_counter()
        tri = self.triangulator.process(k2d, view)
        t1 = time.perf_counter()
        flt = self.filter.process(tri.points_m, tri.valid, tri.t_capture_s, tri.covariance_m2)
        t2 = time.perf_counter()
        n_views = np.where(flt.fresh, tri.n_views, 0).astype(np.int64)
        reproj = np.where(flt.fresh, tri.reproj_px, np.nan)
        g = self.gate.inspect(flt.points_m, flt.valid, n_views, reproj, tri.t_capture_s)
        t3 = time.perf_counter()
        stage.update({"undistort": tri.undistort_ms, "triangulate_kernel": tri.solve_ms,
                      "triangulate": (t1 - t0) * 1e3, "filter": (t2 - t1) * 1e3, "gate": (t3 - t2) * 1e3})
        t_done = host_now_s()
        stage["total"] = (t_done - t_start) * 1e3
        cov_m2 = np.where((flt.fresh & flt.valid)[:, None, None], tri.covariance_m2, np.nan)
        sk = Skeleton3D(seq=int(k2d.seq), t_capture_s=float(k2d.t_capture_s), points_m=flt.points_m.copy(),
                        valid=flt.valid.copy(), n_views=n_views, reproj_px=reproj, tracking_state=g.tracking_state,
                        filtered=flt.mode, backend=str(k2d.backend), t_host_rx_s=t_host_rx_s, t_host_done_s=t_done,
                        stage_ms=stage, covariance_m2=cov_m2)
        self.last_k2d, self.last_triangulation, self.last_filter, self.last_gate = k2d, tri, flt, g
        self.last_skeleton = sk
        return sk
