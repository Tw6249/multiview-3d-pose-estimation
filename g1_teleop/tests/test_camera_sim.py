"""camera_rig.sim_backend: determinism, arrival order, drops / misses / corrupt frames, skew, unsynchronised and dead
cameras, stalls, identity stamps (pure numpy: vision and robot runtimes). Simulation only."""
from __future__ import annotations

import numpy as np
import pytest

from g1_teleop.camera_rig.sim_backend import SimRigConfig, SimulatedRig, decode_stamp


def _fields(r):
    return (r.serial, r.frame_num, r.dev_timestamp_s, r.host_rx_s, r.lost_packets,
            None if r.image is None else r.image.tobytes())


def test_same_seed_same_records_other_seed_differs():
    cfg = SimRigConfig(n_frames=50, host_jitter_s=2e-3, drop_prob=0.05, corrupt_prob=0.05, miss_prob=0.02,
                       timestamp_jitter_s=1e-6, seed=11)
    a = [_fields(r) for r in SimulatedRig(cfg).records()]
    b = [_fields(r) for r in SimulatedRig(cfg).records()]
    assert a == b
    c = [_fields(r) for r in SimulatedRig(SimRigConfig(**{**cfg.__dict__, "seed": 12})).records()]
    assert a != c


def test_arrival_order_and_per_camera_frame_order():
    cfg = SimRigConfig(n_frames=200, host_jitter_s=5e-3, host_jitter_dist="exponential",
                       camera_delay_s=(0.0, 1e-3, 2e-3, 3e-3), seed=2)
    rig = SimulatedRig(cfg)
    recs = list(rig.records())
    rx = [r.host_rx_s for r in recs]
    assert rx == sorted(rx)
    for s in cfg.camera_serials:
        mine = [r for r in recs if r.serial == s]
        assert [r.frame_num for r in mine] == list(range(1, 201))
        assert all(np.diff([r.host_rx_s for r in mine]) >= 0)
    first4 = {r.serial for r in recs[:4]}
    assert len(recs) == 800 and len(first4) >= 1


def test_drops_misses_and_corrupt_frames():
    cfg = SimRigConfig(n_frames=20, drops=((3, 1),), misses=((5, 2),), corrupt=((7, 0),))
    rig = SimulatedRig(cfg)
    T = rig.truth
    assert T.produced[1, 3] and not T.delivered[1, 3]            # lost in transit: produced, not delivered
    assert not T.produced[2, 5] and not T.delivered[2, 5]        # missed trigger: nothing produced
    assert T.delivered[0, 7] and T.corrupt[0, 7]
    recs = {(r.serial, r.frame_num): r for r in rig.records()}
    cam1 = sorted(fn for (s, fn) in recs if s == "SIM01")
    assert 4 not in cam1 and len(cam1) == 19                     # frame number 4 (trigger 3) never arrives
    cam2 = sorted(fn for (s, fn) in recs if s == "SIM02")
    assert cam2 == list(range(1, 20))                            # missed trigger: no frame-number gap
    bad = recs[("SIM00", 8)]
    assert bad.image is None and bad.lost_packets > 0
    assert list(rig.expected_complete_triggers()) == [k for k in range(20) if k not in (3, 5, 7)]


def test_skew_unsynced_and_dead_cameras_and_clock_model():
    cfg = SimRigConfig(n_frames=30, exposure_skew_s=(0.0, 1e-4, 0.0, 0.0), unsynced_cams=(2,),
                       unsynced_offset_s=3e-3, dead_cams=(3,), drift_ppm=100.0, min_delay_s=0.004)
    rig = SimulatedRig(cfg)
    T = rig.truth
    k = np.arange(30)
    assert np.allclose(T.timestamp_dev_s[1] - T.trigger_dev_s, 1e-4)
    assert np.allclose(T.timestamp_dev_s[2] - T.trigger_dev_s, 3e-3)             # wrong timestamp ...
    assert np.allclose(T.host_rx_s[2] - T.host_rx_s[0], 0.0, atol=1e-12)          # ... exposure on time
    assert not T.delivered[3].any() and not any(r.serial == "SIM03" for r in rig.records())
    assert np.allclose(T.trigger_host_s, 50.0 + k / 60.0 * (1 + 100e-6))
    assert np.allclose(T.host_rx_s[0] - T.trigger_host_s, 0.004)
    assert np.allclose(T.host_from_dev(T.trigger_dev_s), T.trigger_host_s)


def test_stall_holds_frames_until_its_end_in_order():
    cfg = SimRigConfig(n_frames=60, stalls=((0.2, 0.25),))
    rig = SimulatedRig(cfg)
    rx = rig.truth.host_rx_s
    held = (rig.truth.trigger_host_s + 0.004 >= 50.2) & (rig.truth.trigger_host_s + 0.004 < 50.45)
    assert held.sum() >= 14
    assert np.all(rx[:, held] >= 50.45) and np.all(np.diff(rx[0]) >= 0)


def test_identity_stamp_and_bgr8_images():
    rig = SimulatedRig(SimRigConfig(n_frames=3, pixel_format="BGR8", image_shape=(5, 7, 3)))
    img = rig.frame_image(2, 1)
    assert img.shape == (5, 7, 3) and img.dtype == np.uint8 and decode_stamp(img) == (2, 1)
    assert not np.array_equal(rig.frame_image(2, 1), rig.frame_image(2, 2))
    assert decode_stamp(np.zeros((4, 4), np.uint8)) is None


def test_invalid_configurations():
    with pytest.raises(ValueError):
        SimRigConfig(camera_serials=())
    with pytest.raises(ValueError):
        SimRigConfig(image_shape=(2, 2))                 # too small for the stamp
    with pytest.raises(ValueError):
        SimRigConfig(pixel_format="BGR8", image_shape=(8, 8))
    with pytest.raises(ValueError):
        SimRigConfig(exposure_skew_s=(0.0,))
    with pytest.raises(ValueError):
        SimRigConfig(drop_prob=1.5)
    with pytest.raises(ValueError):
        SimRigConfig(dead_cams=(9,))
