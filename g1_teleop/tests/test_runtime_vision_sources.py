"""runtime/sources.py: FrameBundle sources of the vision process.

MAMMA (skipped if the asset is missing; needs cv2): bundles validate, match the rig size and serial order, carry
t_capture_s = k / 30 and decoder times within 2 ms, the calibration convention places camera A001 at its recorded
centre; raw recordings (camera_rig.recorder, numpy only, both runtimes): bit-identical images, rig from the recorded
calibration asset, sha256 rule; live source: constructing it touches no camera; the real rig only with
G1T_HARDWARE=1 (@pytest.mark.hardware, never run while this package was built)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g1_teleop.assets import asset_entry
from g1_teleop.contracts.camera import load_rig_calibration_json
from g1_teleop.contracts.conventions import host_now_s
from g1_teleop.contracts.messages import FrameBundle

from .conftest import require_asset


def test_mamma_bundles_validate_and_match_the_rig():
    pytest.importorskip("cv2")
    pytest.importorskip("yaml")
    require_asset("mamma_raw")
    from g1_teleop.runtime.sources import MammaVideoSource
    src = MammaVideoSource(decode_wh=(960, 540), max_frames=3)
    assert src.rig.serials == ("A001", "B001", "C001", "D001") and src.fps == 30.0
    assert all(tuple(c.image_size_wh) == (960, 540) for c in src.rig.cameras)
    # convention ("wxyz", "c2w", "centre"): A001's translation (0, 0, 1.634 m) is its camera centre
    assert np.allclose(src.rig.camera("A001").centre_w, [0.0, 0.0, 1.6341323517870652], atol=1e-6)
    bundles = list(src)
    assert len(bundles) == 3
    for k, b in enumerate(bundles):
        b.validate()
        assert b.images.shape == (4, 540, 960, 3) and b.pixel_format == "BGR8" and b.seq == k
        assert b.t_capture_s == pytest.approx(k / 30.0) and np.all(np.abs(b.dev_timestamps_s - k / 30.0) <= 0.002)
        assert b.camera_serials == src.rig.serials and not b.images.flags.writeable
    assert src.stats()["frames_decoded"] == 3
    src.close()
    src.close()                                                  # idempotent


def _record(tmp_path, serials, *, sha256):
    from g1_teleop.camera_rig.recorder import RawRecorder
    rec = RawRecorder(tmp_path / "rec", camera_serials=serials, pixel_format="BayerRG8", image_shape=(620, 812),
                      fps=60.0, exposure_us=6000.0, binning=2, calibration_asset="calib_rig_bin2",
                      calibration_sha256=sha256)
    rng = np.random.default_rng(3)
    sent = []
    for k in range(3):
        img = rng.integers(0, 255, size=(len(serials), 620, 812), dtype=np.uint8)
        t = 1000.0 + k / 60.0
        b = FrameBundle(seq=k, t_capture_s=t, t_host_rx_s=host_now_s(), images=img, pixel_format="BayerRG8",
                        valid_cam_mask=np.ones(len(serials), bool), dev_timestamps_s=np.full(len(serials), t),
                        camera_serials=tuple(serials), exposure_us=6000.0)
        rec.submit(b)
        sent.append(b)
    rec.close()
    return tmp_path / "rec", sent


def test_raw_recording_source_round_trip_with_its_calibration(tmp_path):
    rig = load_rig_calibration_json(require_asset("calib_rig_bin2"))
    from g1_teleop.runtime.sources import RawRecordingSource
    path, sent = _record(tmp_path, rig.serials, sha256=asset_entry("calib_rig_bin2")["sha256"])
    src = RawRecordingSource(path)
    assert src.rig.serials == rig.serials and src.fps == 60.0 and src.host_rx_comparable
    got = list(src)
    assert len(got) == 3
    for a, b in zip(sent, got):
        b.validate()
        assert np.array_equal(a.images, b.images) and a.seq == b.seq and a.t_capture_s == b.t_capture_s
        assert b.t_host_rx_s > a.t_host_rx_s                       # restamped at replay (this process's clock)
    src.close()


def test_raw_recording_with_another_calibration_hash_is_refused(tmp_path):
    rig = load_rig_calibration_json(require_asset("calib_rig_bin2"))
    from g1_teleop.runtime.sources import RawRecordingSource
    path, _ = _record(tmp_path, rig.serials, sha256="f" * 64)
    with pytest.raises(ValueError, match="calibration"):
        RawRecordingSource(path)


def test_live_source_construction_touches_no_camera():
    require_asset("calib_rig_bin2")
    from g1_teleop.runtime.sources import LiveCameraSource
    src = LiveCameraSource()
    assert src.hw is None and src.session is None and src.n_frames is None
    assert len(src.rig.serials) == 4 and math.isfinite(src.fps)
    src.close()


@pytest.mark.hardware
def test_live_rig_delivers_valid_bundles():
    """HARDWARE (operator): opens the four cameras of configs/camera_rig.json and reads three bundles."""
    from g1_teleop.runtime.sources import LiveCameraSource
    src = LiveCameraSource()
    try:
        it = iter(src)
        for _ in range(3):
            b = next(it)
            b.validate()
            assert b.camera_serials == src.rig.serials
    finally:
        src.close()
