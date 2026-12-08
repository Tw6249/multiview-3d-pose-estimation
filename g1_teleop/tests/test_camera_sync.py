"""camera_rig.sync: bundle assembly with skew, drops, corrupt frames, out-of-order arrival, late / duplicate / future
frames, degraded mode, frame-number consistency (pure numpy: vision and robot runtimes)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g1_teleop.camera_rig.sim_backend import SimRigConfig, SimulatedRig, decode_stamp
from g1_teleop.camera_rig.sync import BundleAssembler, BundleStats, FrameRecord, bundle_skew_s, phase_centred_origin

SERIALS = ("SIM00", "SIM01", "SIM02", "SIM03")
FPS = 60.0


def _asm(**kw) -> BundleAssembler:
    kw.setdefault("max_skew_s", 1e-4)
    kw.setdefault("exposure_us", 6000.0)
    return BundleAssembler(kw.pop("serials", SERIALS), FPS, **kw)


def _run(asm: BundleAssembler, records) -> list:
    out = []
    for r in records:
        out.extend(asm.push(r))
    out.extend(asm.flush())
    return out


def _rec(cam: int, k: int, *, t0=100.0, dt=0.0, rx=None, img=True, frame_num=None, shape=(4, 6)) -> FrameRecord:
    t = t0 + k / FPS + dt
    image = np.full(shape, (16 * cam + k) % 256, np.uint8) if img else None
    return FrameRecord(SERIALS[cam], k + 1 if frame_num is None else frame_num, t,
                       (5.0 + k / FPS + 0.004 + 1e-4 * cam) if rx is None else rx, image, 0 if img else 2)


def _check_bundle(b, rig: SimulatedRig) -> None:
    b.validate()
    assert not b.images.flags.writeable and not b.valid_cam_mask.flags.writeable
    for c in range(b.n_cams):
        if b.valid_cam_mask[c]:
            assert decode_stamp(b.images[c]) == (c, b.seq)            # never a stale or misplaced view
            assert b.dev_timestamps_s[c] == rig.truth.timestamp_dev_s[c, b.seq]
        else:
            assert not b.images[c].any() and math.isnan(b.dev_timestamps_s[c])


def test_complete_bundles_with_jitter_stagger_and_skew():
    cfg = SimRigConfig(n_frames=240, host_jitter_s=2e-3, timestamp_jitter_s=3e-6, drift_ppm=50.0,
                       exposure_skew_s=(0.0, 8e-6, -6e-6, 3e-6), camera_delay_s=(0.0, 3e-4, 6e-4, 9e-4), seed=3)
    rig = SimulatedRig(cfg)
    asm = _asm(max_rx_spread_s=0.05)
    out = _run(asm, rig.records())
    assert [b.seq for b in out] == list(range(240))                 # seq = trigger index, strictly increasing
    for b in out:
        _check_bundle(b, rig)
        assert b.t_capture_s == pytest.approx(float(np.mean(rig.truth.timestamp_dev_s[:, b.seq])), abs=1e-9)
        assert b.t_host_rx_s == pytest.approx(float(np.max(rig.truth.host_rx_s[:, b.seq])), abs=1e-12)
        assert b.pixel_format == "BayerRG8" and b.camera_serials == SERIALS and b.exposure_us == 6000.0
    st = asm.stats()
    assert st["bundles_emitted"] == 240 and st["slots_incomplete"] == 0 and st["slots_spread_rejected"] == 0
    assert st["complete_fraction_of_span"] == 1.0 and st["open_slots"] == 0
    assert all(c["used"] == 240 and c["late"] == 0 for c in st["per_camera"].values())


def test_median_skew_gate_boundary():
    # cam 3 at +90 us and +110 us from the other three (median = their time): accepted / rejected
    for dt, ok in ((9.0e-5, True), (1.1e-4, False)):
        asm = _asm()
        recs = [_rec(c, 0, dt=dt if c == 3 else 0.0) for c in range(4)] + [_rec(c, 1) for c in range(4)]
        out = _run(asm, recs)
        assert [b.seq for b in out] == ([0, 1] if ok else [1])
        if not ok:
            assert asm.stats()["slots_spread_rejected"] == 1
            assert asm.stats()["per_camera"]["SIM03"]["spread_outlier"] == 1
    lo, dev = bundle_skew_s(out[0])
    assert lo == 0.0 and dev == 0.0


def test_unsynced_camera_rejects_every_bundle_in_complete_mode():
    rig = SimulatedRig(SimRigConfig(n_frames=60, unsynced_cams=(2,), unsynced_offset_s=3e-3))
    asm = _asm()
    assert _run(asm, rig.records()) == []
    st = asm.stats()
    assert st["slots_spread_rejected"] == 60 and st["per_camera"]["SIM02"]["spread_outlier"] == 60


def test_degraded_mode_marks_the_invalid_camera():
    rig = SimulatedRig(SimRigConfig(n_frames=60, unsynced_cams=(2,), unsynced_offset_s=3e-3, host_jitter_s=1e-3))
    asm = _asm(min_valid_cams=3)
    out = _run(asm, rig.records())
    assert [b.seq for b in out] == list(range(60))
    for b in out:
        _check_bundle(b, rig)
        assert b.valid_cam_mask.tolist() == [True, True, False, True] and b.bundle_valid
    assert asm.stats()["bundles_partial"] == 60


def test_drops_corrupt_and_missed_triggers_are_counted_and_never_reused():
    cfg = SimRigConfig(n_frames=120, host_jitter_s=1e-3, drops=((10, 1), (11, 1), (50, 3)), corrupt=((20, 2),),
                       misses=((70, 0),), seed=5)
    rig = SimulatedRig(cfg)
    asm = _asm()
    out = _run(asm, rig.records())
    expected = [k for k in range(120) if k not in (10, 11, 20, 50, 70)]
    assert [b.seq for b in out] == expected == list(rig.expected_complete_triggers())
    for b in out:
        _check_bundle(b, rig)
    st = asm.stats()
    pc = st["per_camera"]
    assert st["slots_incomplete"] == 5
    assert pc["SIM01"]["frames_lost_in_transit"] == 2 and pc["SIM03"]["frames_lost_in_transit"] == 1
    assert pc["SIM02"]["corrupt"] == 1
    assert pc["SIM00"]["slots_without_frame"] == 1 and pc["SIM00"]["frames_lost_in_transit"] == 0
    assert all(c["late"] == 0 and c["duplicate"] == 0 for c in pc.values())


def test_out_of_order_arrival_across_cameras_gives_the_same_bundles():
    rig = SimulatedRig(SimRigConfig(n_frames=90, host_jitter_s=2e-3, seed=7))
    ref = [b.seq for b in _run(_asm(), rig.records())]
    rng = np.random.default_rng(0)
    recs = list(rig.records())
    for _ in range(5):                                   # interleave cameras differently, keep each camera's order
        streams = {s: [r for r in recs if r.serial == s] for s in SERIALS}
        mixed = []
        while any(streams.values()):
            live = [s for s in SERIALS if streams[s]]
            mixed.append(streams[live[int(rng.integers(len(live)))]].pop(0))
        asm = _asm()
        out = _run(asm, mixed)
        # a camera may run ahead of the others by more than max_pending_slots: those slots are counted, never wrong
        assert all(b.seq in ref for b in out) and [b.seq for b in out] == sorted({b.seq for b in out})
        for b in out:
            _check_bundle(b, rig)
        st = asm.stats()
        assert st["bundles_emitted"] + st["slots_incomplete"] + st["slots_spread_rejected"] <= 90
    # bounded reordering (each camera at most 2 slots ahead of the others) loses nothing
    order = sorted(recs, key=lambda r: (r.frame_num + 2 * (SERIALS.index(r.serial) % 2), SERIALS.index(r.serial)))
    assert [b.seq for b in _run(_asm(), order)] == ref


def test_late_frame_is_counted_and_not_reused():
    asm = _asm()
    out = []
    for c in range(3):
        out += asm.push(_rec(c, 0))                     # slot 0 waits for camera 3
    for c in range(4):
        out += asm.push(_rec(c, 1))                     # slot 1 completes -> slot 0 is closed
    out += asm.push(_rec(3, 0))                          # camera 3's slot-0 frame arrives late
    assert [b.seq for b in out] == [1]
    assert out[0].images[3, 0, 0] == (16 * 3 + 1) % 256  # camera 3's view is its slot-1 frame
    st = asm.stats()
    assert st["per_camera"]["SIM03"]["late"] == 1 and st["slots_incomplete"] == 1


def test_duplicate_unknown_serial_bad_timestamp_bad_shape():
    asm = _asm()
    recs = [_rec(c, 0) for c in range(4)]
    out = []
    out += asm.push(recs[0])
    out += asm.push(_rec(0, 0, dt=1e-6))                # duplicate of camera 0 in slot 0
    out += asm.push(FrameRecord("NOPE", 1, 100.0, 5.0, np.zeros((4, 6), np.uint8)))
    out += asm.push(FrameRecord("SIM01", 1, float("nan"), 5.0, np.zeros((4, 6), np.uint8)))
    out += asm.push(FrameRecord("SIM01", 1, 100.0, 5.0, np.zeros((5, 6), np.uint8)))   # wrong shape -> corrupt
    out += asm.push(recs[2]) + asm.push(recs[3])
    st = asm.stats()
    assert out == []
    assert st["unknown_serial"] == 1 and st["per_camera"]["SIM01"]["bad_timestamp"] == 1
    assert st["per_camera"]["SIM00"]["duplicate"] == 1
    assert st["per_camera"]["SIM01"]["bad_shape"] == 1 and st["per_camera"]["SIM01"]["corrupt"] == 1
    assert asm.flush() == [] and asm.stats()["slots_incomplete"] == 1   # slot 0: camera 1 corrupt


def test_future_frames_and_host_arrival_guard():
    asm = _asm(max_future_slots=10, max_rx_spread_s=0.05)
    out = []
    for k in range(3):
        for c in range(3):
            out += asm.push(_rec(c, k))
        out += asm.push(_rec(3, k, dt=2.0))             # camera 3 two seconds ahead: far in the future
    assert out == [] and asm.stats()["per_camera"]["SIM03"]["future"] == 3
    asm = _asm(max_rx_spread_s=0.05)
    recs = [_rec(c, 0) for c in range(3)] + [_rec(3, 0, rx=4.0)]   # same device time, arrived 1 s earlier
    out = _run(asm, recs)
    assert out == [] and asm.stats()["per_camera"]["SIM03"]["rx_outlier"] == 1


def test_dead_camera_complete_mode_keeps_memory_bounded():
    rig = SimulatedRig(SimRigConfig(n_frames=300, dead_cams=(1,), host_jitter_s=1e-3))
    asm = _asm()
    max_open = 0
    for r in rig.records():
        assert asm.push(r) == []
        max_open = max(max_open, asm.stats()["open_slots"])
    assert max_open <= asm.max_pending_slots + 2
    assert asm.flush() == [] and asm.stats()["slots_incomplete"] == 300


def test_dead_camera_degraded_mode_with_host_deadline():
    cfg = SimRigConfig(n_frames=120, dead_cams=(1,), host_jitter_s=1e-3, camera_delay_s=(0, 0, 2e-4, 4e-4))
    rig = SimulatedRig(cfg)
    asm = _asm(min_valid_cams=3, max_wait_s=1.0 / FPS)
    out = _run(asm, rig.records())
    assert [b.seq for b in out] == list(range(120))
    for b in out:
        _check_bundle(b, rig)
        assert b.valid_cam_mask.tolist() == [True, False, True, True]
        # available within about one period after its last view (deadline closing), never later than 2 periods
        assert b.t_host_rx_s - np.nanmax(rig.truth.host_rx_s[:, b.seq]) <= 2.0 / FPS


def test_explicit_origin_seq_is_trigger_index_and_before_origin_is_dropped():
    rig = SimulatedRig(SimRigConfig(n_frames=30, t0_dev_s=1000.0))
    asm = _asm(t0_s=1000.0 + 10 / FPS)                 # origin = trigger 10
    out = _run(asm, rig.records())
    assert [b.seq for b in out] == list(range(20))
    assert asm.stats()["per_camera"]["SIM00"]["before_origin"] == 10
    asm2 = _asm()
    asm2.set_origin(1000.0)
    assert [b.seq for b in _run(asm2, rig.records())] == list(range(30))
    with pytest.raises(RuntimeError):
        asm2.set_origin(1000.0)


def test_phase_centred_origin_groups_free_running_phases():
    t_ref = 500.0
    phases = np.array([0.40, 0.55, 0.62, 0.48]) / FPS    # around a slot boundary for camera 0's own origin
    origin = phase_centred_origin(t_ref + phases + np.array([0, 2, 1, 3]) / FPS, FPS)
    x = (t_ref + phases - origin) * FPS
    assert np.all(np.abs(x - np.round(x)) < 0.2) and len(set(np.round(x).astype(int))) == 1
    with pytest.raises(ValueError):
        phase_centred_origin([], FPS)


def test_bgr8_bundles_and_shape_adoption():
    cfg = SimRigConfig(n_frames=10, pixel_format="BGR8", image_shape=(6, 8, 3))
    rig = SimulatedRig(cfg)
    asm = _asm(pixel_format="BGR8")
    out = _run(asm, rig.records())
    assert len(out) == 10 and out[0].images.shape == (4, 6, 8, 3) and asm.image_shape == (6, 8, 3)
    for b in out:
        _check_bundle(b, rig)


def test_bundle_stats_summary():
    rig = SimulatedRig(SimRigConfig(n_frames=120, drops=((5, 0),), timestamp_jitter_s=2e-6))
    stats = BundleStats(gate_max_skew_s=1e-4)
    for b in _run(_asm(), rig.records()):
        stats.submit(b)
    s = stats.summary(expected_slots=120, n_cams=4)
    assert s["bundles"] == 119 and s["complete_fraction"] == pytest.approx(119 / 120)
    assert s["gate_pass_fraction"] == pytest.approx(119 / 120)
    assert 0.0 < s["spread_us_p50"] <= s["spread_us_p99"] <= s["spread_us_max"] < 30.0
    assert s["slot_rate_hz"] == pytest.approx(60.0, abs=1e-3)


def test_configuration_errors():
    with pytest.raises(ValueError):
        BundleAssembler((), FPS, max_skew_s=1e-4, exposure_us=1.0)
    with pytest.raises(ValueError):
        BundleAssembler(("a", "a"), FPS, max_skew_s=1e-4, exposure_us=1.0)
    with pytest.raises(ValueError):
        _asm(min_valid_cams=5)
    with pytest.raises(ValueError):
        _asm(pixel_format="RGB16")
    with pytest.raises(ValueError):
        _asm(image_shape=(4, 6, 3))
    with pytest.raises(ValueError):
        BundleAssembler(SERIALS, 0.0, max_skew_s=1e-4, exposure_us=1.0)
