"""Live operator preview of the vision process: camera mosaic with 2D keypoints + Skeleton3D panel + status line,
written as one JPEG file that the console (web / GTK) shows. New file.

Input    offer(bundle, k2d, skeleton, published, stage_ms, fresh) once per processed frame from VisionProcess.step()
         (after the publish). The bundle images are the source's read-only arrays (camera_rig/sync.py never modifies a
         bundle in place), so only references are handed over; nothing is copied on the caller's thread.
Output   one JPEG at `path`, replaced atomically (tmp + os.replace) at most `max_hz` times per second. The header shows
         seq, capture time, host wall-clock, tracking state, published status and the perception / total stage times.
         The image is a display aid for the operator, not a measurement: nothing reads it back into the pipeline.
Units / time: metres (Skeleton3D, world frame of the rig calibration), seconds; the wall-clock stamp on the image is
         host local time so a stale picture is visible; the console additionally compares the file mtime to now.
Failure  rendering runs on one daemon thread with a latest-wins slot: offer() never blocks and never raises. A
         rendering error is counted, printed once to stderr, and the preview stops updating (the file's mtime ages and
         the console marks it stale); the vision process and the bus are not affected. close() stops the thread and
         removes the file so a finished run never leaves a picture that looks live.
Verification g1_teleop/tests/test_live_preview.py (synthetic bundle -> JPEG written, rate limit, close removes the
         file, offer() cost); stage-time comparison with / without the preview on a replay run.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np


class LivePreview:
    def __init__(self, path: str | Path, vcfg: dict, *, max_hz: float = 10.0, title: str = "") -> None:
        if max_hz <= 0:
            raise ValueError("max_hz must be > 0")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.vcfg = dict(vcfg)
        self.min_period_s = 1.0 / float(max_hz)
        self.title = str(title)
        self.n_offered = 0
        self.n_accepted = 0
        self.n_written = 0
        self.n_errors = 0
        self.render_ms: list[float] = []
        self._slot = None
        self._last_accept = -math.inf
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._lookat: np.ndarray | None = None
        self._heading_xy: np.ndarray | None = None          # smoothed unit vector of the published root yaw
        self._thread = threading.Thread(target=self._loop, name="live-preview", daemon=True)
        self._thread.start()

    # -- caller side (vision loop) -------------------------------------------------------------------------------------
    def offer(self, bundle, k2d, skeleton, published, stage_ms: dict, fresh=None) -> bool:
        """Hand the latest frame to the renderer if max_hz allows; never blocks or raises. True if accepted."""
        try:
            self.n_offered += 1
            now = time.monotonic()
            if self._stop or now - self._last_accept < self.min_period_s:
                return False
            self._last_accept = now
            with self._lock:
                self._slot = (bundle, k2d, skeleton, published, dict(stage_ms), fresh)
            self._wake.set()
            self.n_accepted += 1
            return True
        except Exception:                                   # never disturb the vision loop
            return False

    def close(self, *, remove: bool = True) -> None:
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=2.0)
        if remove:
            try:
                self.path.unlink()
            except OSError:
                pass

    def stats(self) -> dict:
        r = np.asarray(self.render_ms, dtype=np.float64)
        return {"path": str(self.path), "max_hz": 1.0 / self.min_period_s, "offered": self.n_offered,
                "accepted": self.n_accepted, "written": self.n_written, "errors": self.n_errors,
                "render_ms_p50": float(np.median(r)) if r.size else None,
                "render_ms_max": float(r.max()) if r.size else None}

    # -- renderer thread -----------------------------------------------------------------------------------------------
    def _loop(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            if self._stop:
                return
            with self._lock:
                item, self._slot = self._slot, None
            if item is None:
                continue
            t0 = time.perf_counter()
            try:
                self._write(self.render(*item))
                self.n_written += 1
                self.render_ms.append((time.perf_counter() - t0) * 1e3)
            except Exception as exc:                        # noqa: BLE001 - reported, preview stops updating
                self.n_errors += 1
                if self.n_errors == 1:
                    print(f"[live_preview] rendering failed, preview stops updating: {exc!r}", file=sys.stderr,
                          flush=True)
                self._stop = True
                return

    def _write(self, img: np.ndarray) -> None:
        import cv2
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(self.vcfg.get("jpeg_quality", 85))])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(buf.tobytes())
        os.replace(tmp, self.path)

    def render(self, bundle, k2d, skeleton, published, stage_ms: dict, fresh=None) -> np.ndarray:
        import cv2
        from ..contracts.conventions import yaw_from_quat_wxyz
        from .vision_process import KP, draw_camera_mosaic, draw_skeleton_panel
        mosaic = draw_camera_mosaic(bundle, k2d, self.vcfg)
        mh, mw = mosaic.shape[:2]
        pw = int(self.vcfg["panel_wh"][0])
        ph = mh
        P = np.asarray(skeleton.points_m, dtype=np.float64)
        V = np.asarray(skeleton.valid, dtype=bool)
        lh, rh = KP["left_hip"], KP["right_hip"]
        if V[lh] and V[rh] and np.all(np.isfinite(P[[lh, rh]])):
            mid = 0.5 * (P[lh] + P[rh])
            self._lookat = mid if self._lookat is None else 0.8 * self._lookat + 0.2 * mid
        look = self._lookat if self._lookat is not None else np.array([0.0, 0.0, 0.9])
        pub = str(getattr(published, "status", ""))
        if pub == "tracking":
            try:
                yaw = float(yaw_from_quat_wxyz(np.asarray(published.to_q36(), dtype=np.float64)[3:7]))
                if math.isfinite(yaw):
                    h = np.array([math.cos(yaw), math.sin(yaw)])
                    self._heading_xy = h if self._heading_xy is None else 0.9 * self._heading_xy + 0.1 * h
            except Exception:                                # heading is cosmetic: keep the previous view
                pass
        heading = (math.degrees(math.atan2(self._heading_xy[1], self._heading_xy[0]))
                   if self._heading_xy is not None and np.linalg.norm(self._heading_xy) > 1e-6 else 0.0)
        fr = np.asarray(fresh, dtype=bool) if fresh is not None else V
        panel = draw_skeleton_panel(P, V, fr, (pw, ph), lookat=np.array([look[0], look[1], 0.9]),
                                    distance=float(self.vcfg["skeleton_distance_m"]),
                                    azimuth_deg=heading + float(self.vcfg["view_azimuth_offset_deg"]),
                                    elevation_deg=float(self.vcfg["preview_elevation_deg"]),
                                    title="Skeleton3D (hollow = held)")
        hdr = int(self.vcfg.get("header_h", 36))
        frame = np.zeros((hdr + mh, mw + pw, 3), dtype=np.uint8)
        frame[hdr:, :mw] = mosaic
        frame[hdr:hdr + ph, mw:] = panel
        st = str(skeleton.tracking_state)
        perc, tot = float(stage_ms.get("perception", math.nan)), float(stage_ms.get("total", math.nan))
        line1 = (f"LIVE {self.title} | seq {int(skeleton.seq)} | t_cap {float(skeleton.t_capture_s):.3f} s | "
                 f"{time.strftime('%H:%M:%S')}")
        line2 = f"skeleton {st} | published {pub} | perception {perc:.1f} ms | total {tot:.1f} ms"
        colour = (60, 200, 60) if pub == "tracking" else ((40, 200, 230) if pub == "calibrating" else (60, 60, 230))
        cv2.putText(frame, line1, (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, line2, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        return frame
