"""Ported from scripts/hik_realtime_stream.py (cam_worker) and g1_imitation/core/r1_hik_capture.py
(assemble_synchronized_bundle) (git 97c45ce + working tree 2026-11-11). Changes: the OpenCV conversion code is
CORRECTED (see below); the old code is kept as the explicit mode "legacy_rb_swapped" for A/B comparison with old logs;
Mono8 support added; cv2 is imported lazily.

Bayer / mono -> BGR8 conversion of camera frames (重构方案 §3: input preparation of the 2D keypoint backends).

Input:   one frame, uint8. BayerRG8: (H, W) raw mosaic in GenICam PFNC naming = sensor naming, i.e. the first row
         starts R, G and the second row G, B (R at pixel (0, 0)). Mono8: (H, W). BGR8: (H, W, 3).
Output:  (H, W, 3) uint8, channel order B, G, R, same pixel grid (no resize, no undistortion).
Units / frames / time: pixels of the original sensor grid; no time base (pure per-frame function).
Failure: ValueError on a wrong dtype / shape / pixel format / mode. Nothing is guessed: a frame that is not
         uint8 of the expected rank is rejected, never reinterpreted.
Verification: g1_teleop/tests/test_perc_2d_debayer.py builds synthetic RGGB mosaics of pure red / green / blue
         scenes and checks that red stays red (B, G ~ 0, R ~ value) in the "rggb" mode and that the legacy mode
         reproduces the old live code (R and B exchanged).

Why the old live code is not reproduced by default (measured 2026-11-11, OpenCV 4.11.0):
  OpenCV names Bayer patterns after the 2nd row / 2nd-3rd column of the mosaic, not after the first two pixels.
  cv2.COLOR_BAYER_RG2BGR == cv2.COLOR_BAYER_BGGR2BGR == 48 assumes BLUE at (0, 0); applied to a sensor-RGGB pure-red
  mosaic (R sites = 200) it returns BGR (200, 0, 0), i.e. blue. The sensor-RGGB code is
  cv2.COLOR_BAYER_RGGB2BGR == cv2.COLOR_BAYER_BG2BGR == 46, which returns (0, 0, 200). The old live code
  (hik_realtime_stream.py, hik_record_and_imitate.py, hik_calib_capture.py, r1_hik_capture.py) used
  COLOR_BAYER_RG2BGR on PixelFormat BayerRG8 (0x01080009, MV-CS020-10GC, outputs/hik_check/report.json), so every
  old live / calibration image has red and blue exchanged (bluish skin in the 2026-11-10 calibration captures).
  Geometry is unaffected (same grid); colour-dependent networks (YOLOX, RTMW) saw exchanged channels.
"""
from __future__ import annotations

import numpy as np

# Mode name -> name of the OpenCV conversion constant (resolved lazily, cv2 is optional at import time).
BAYER_RG8_MODES: dict[str, str] = {
    "rggb": "COLOR_BAYER_RGGB2BGR",                # correct for sensor RGGB (== COLOR_BAYER_BG2BGR == 46)
    "legacy_rb_swapped": "COLOR_BAYER_RG2BGR",      # what the old live code called (== BGGR == 48): R/B swapped
}
DEFAULT_BAYER_MODE = "rggb"


def _cv2():
    import cv2   # lazy: the robot runtime has no OpenCV and never imports this module's functions
    return cv2


def bayer_rg8_to_bgr8(raw: np.ndarray, mode: str = DEFAULT_BAYER_MODE) -> np.ndarray:
    """(H, W) uint8 BayerRG8 (sensor RGGB) mosaic -> (H, W, 3) uint8 BGR (OpenCV bilinear demosaicing)."""
    if mode not in BAYER_RG8_MODES:
        raise ValueError(f"unknown Bayer mode {mode!r}; expected one of {tuple(BAYER_RG8_MODES)}")
    a = np.asarray(raw)
    if a.dtype != np.uint8 or a.ndim != 2:
        raise ValueError(f"BayerRG8 frame must be (H, W) uint8, got {a.shape} {a.dtype}")
    if a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError(f"BayerRG8 frame too small: {a.shape}")
    cv2 = _cv2()
    return cv2.cvtColor(np.ascontiguousarray(a), getattr(cv2, BAYER_RG8_MODES[mode]))


def mono8_to_bgr8(raw: np.ndarray) -> np.ndarray:
    a = np.asarray(raw)
    if a.dtype != np.uint8 or a.ndim != 2:
        raise ValueError(f"Mono8 frame must be (H, W) uint8, got {a.shape} {a.dtype}")
    return _cv2().cvtColor(np.ascontiguousarray(a), _cv2().COLOR_GRAY2BGR)


def to_bgr8(image: np.ndarray, pixel_format: str, bayer_mode: str = DEFAULT_BAYER_MODE) -> np.ndarray:
    """One camera frame of a contracts FrameBundle (pixel_format in PIXEL_FORMATS) -> (H, W, 3) uint8 BGR."""
    if pixel_format == "BayerRG8":
        return bayer_rg8_to_bgr8(image, bayer_mode)
    if pixel_format == "Mono8":
        return mono8_to_bgr8(image)
    if pixel_format == "BGR8":
        a = np.asarray(image)
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
            raise ValueError(f"BGR8 frame must be (H, W, 3) uint8, got {a.shape} {a.dtype}")
        return a
    raise ValueError(f"unsupported pixel format {pixel_format!r}")


def rggb_mosaic_from_bgr(bgr: np.ndarray) -> np.ndarray:
    """Sample a BGR image on a sensor-RGGB grid: (H, W, 3) uint8 -> (H, W) uint8 BayerRG8 mosaic.

    Synthetic-data helper (tests, benchmarks): R at (even row, even col), G at the two mixed sites, B at
    (odd row, odd col). It is the forward model the "rggb" conversion inverts.
    """
    a = np.asarray(bgr)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) uint8, got {a.shape} {a.dtype}")
    m = np.empty(a.shape[:2], dtype=np.uint8)
    m[0::2, 0::2] = a[0::2, 0::2, 2]
    m[0::2, 1::2] = a[0::2, 1::2, 1]
    m[1::2, 0::2] = a[1::2, 0::2, 1]
    m[1::2, 1::2] = a[1::2, 1::2, 0]
    return m
