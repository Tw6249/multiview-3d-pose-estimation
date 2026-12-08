"""perc_2d: Bayer / pixel-format conversion (perception_3d/debayer.py). Red must stay red on a sensor-RGGB mosaic."""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from g1_teleop.perception_3d.debayer import (  # noqa: E402
    bayer_rg8_to_bgr8, rggb_mosaic_from_bgr, to_bgr8,
)


def _rggb(r: int, g: int, b: int, h: int = 16, w: int = 20) -> np.ndarray:
    """Sensor RGGB mosaic of a uniform scene: R at (even, even), G at mixed sites, B at (odd, odd)."""
    m = np.zeros((h, w), np.uint8)
    m[0::2, 0::2] = r
    m[0::2, 1::2] = g
    m[1::2, 0::2] = g
    m[1::2, 1::2] = b
    return m


@pytest.mark.parametrize("rgb", [(200, 0, 0), (0, 180, 0), (0, 0, 220), (200, 120, 40)])
def test_rggb_mode_keeps_colours(rgb):
    r, g, b = rgb
    out = bayer_rg8_to_bgr8(_rggb(r, g, b))
    centre = out[4:-4, 4:-4].reshape(-1, 3).astype(int)          # away from the demosaic border
    assert np.all(np.abs(centre - np.array([b, g, r])) <= 1), centre[:3]


def test_red_stays_red_and_legacy_mode_reproduces_the_old_swap():
    raw = _rggb(200, 0, 0)
    good = bayer_rg8_to_bgr8(raw, "rggb")[8, 8]
    old = bayer_rg8_to_bgr8(raw, "legacy_rb_swapped")[8, 8]
    assert tuple(good) == (0, 0, 200)              # B, G, R: red
    assert tuple(old) == (200, 0, 0)               # the old live code turned red into blue
    # the old code's constant is exactly what the legacy mode calls
    assert np.array_equal(bayer_rg8_to_bgr8(raw, "legacy_rb_swapped"), cv2.cvtColor(raw, cv2.COLOR_BAYER_RG2BGR))
    assert cv2.COLOR_BAYER_RGGB2BGR == cv2.COLOR_BAYER_BG2BGR != cv2.COLOR_BAYER_RG2BGR


def test_mosaic_round_trip_on_smooth_image():
    yy, xx = np.mgrid[0:64, 0:80]
    bgr = np.stack([(xx * 3) % 256, (yy * 4) % 256, ((xx + yy) * 2) % 256], axis=-1).astype(np.uint8)
    bgr = cv2.GaussianBlur(bgr, (7, 7), 2.0)
    back = bayer_rg8_to_bgr8(rggb_mosaic_from_bgr(bgr))
    err = np.abs(back[4:-4, 4:-4].astype(int) - bgr[4:-4, 4:-4].astype(int))
    assert float(err.mean()) < 3.0                 # bilinear demosaic of a smooth image
    swapped = bayer_rg8_to_bgr8(rggb_mosaic_from_bgr(bgr), "legacy_rb_swapped")
    assert np.abs(swapped[4:-4, 4:-4, ::-1].astype(int) - bgr[4:-4, 4:-4].astype(int)).mean() < 3.0


def test_formats_and_rejections():
    mono = np.full((6, 8), 77, np.uint8)
    assert np.all(to_bgr8(mono, "Mono8") == 77) and to_bgr8(mono, "Mono8").shape == (6, 8, 3)
    bgr = np.zeros((6, 8, 3), np.uint8)
    assert to_bgr8(bgr, "BGR8") is bgr
    with pytest.raises(ValueError):
        to_bgr8(mono.astype(np.uint16), "BayerRG8")
    with pytest.raises(ValueError):
        to_bgr8(bgr, "BayerRG8")
    with pytest.raises(ValueError):
        to_bgr8(mono, "YUV422")
    with pytest.raises(ValueError):
        bayer_rg8_to_bgr8(mono, "rg")
