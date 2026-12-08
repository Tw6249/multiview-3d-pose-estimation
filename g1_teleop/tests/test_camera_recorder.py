"""camera_rig.recorder: bit-exact raw round trip (drops, an invalid camera, writer-queue drops), replay order /
timestamps / pacing, truncated files, BGR8, format checks (pure numpy: vision and robot runtimes)."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from g1_teleop.camera_rig.recorder import (FORMAT_NAME, INDEX_FILE, META_FILE, RawRecorder, RawReplay, RecorderError,
                                           raw_file_name)
from g1_teleop.camera_rig.sim_backend import SimRigConfig, SimulatedRig
from g1_teleop.camera_rig.sync import BundleAssembler
from g1_teleop.contracts.messages import FrameBundle


def _bundles(cfg: SimRigConfig, **asm_kw) -> list[FrameBundle]:
    rig = SimulatedRig(cfg)
    asm = BundleAssembler(cfg.camera_serials, cfg.fps, max_skew_s=1e-4, exposure_us=cfg.exposure_us,
                          pixel_format=cfg.pixel_format, **asm_kw)
    out = []
    for r in rig.records():
        out.extend(asm.push(r))
    return out + asm.flush()


def _recorder(path, cfg: SimRigConfig, **kw) -> RawRecorder:
    return RawRecorder(path, camera_serials=cfg.camera_serials, pixel_format=cfg.pixel_format,
                       image_shape=cfg.image_shape, fps=cfg.fps, exposure_us=cfg.exposure_us, binning=2,
                       gains_db={s: 1.5 for s in cfg.camera_serials}, trigger_mode="ptp_action",
                       calibration_asset="calib_rig_bin2", calibration_sha256="ab" * 32, **kw)


def _same(a: FrameBundle, b: FrameBundle) -> bool:
    return (a.seq == b.seq and a.t_capture_s == b.t_capture_s and a.t_host_rx_s == b.t_host_rx_s
            and a.images.dtype == b.images.dtype and a.images.shape == b.images.shape
            and a.images.tobytes() == b.images.tobytes() and a.pixel_format == b.pixel_format
            and np.array_equal(a.valid_cam_mask, b.valid_cam_mask) and a.valid_cam_mask.dtype == b.valid_cam_mask.dtype
            and np.array_equal(a.dev_timestamps_s, b.dev_timestamps_s, equal_nan=True)
            and a.dev_timestamps_s.dtype == b.dev_timestamps_s.dtype
            and tuple(a.camera_serials) == tuple(b.camera_serials) and a.exposure_us == b.exposure_us)


def test_round_trip_is_bit_exact_with_drops_and_an_invalid_camera(tmp_path):
    cfg = SimRigConfig(n_frames=150, image_shape=(31, 41), host_jitter_s=2e-3, timestamp_jitter_s=2e-6,
                       drift_ppm=30.0, drops=((7, 0), (8, 1), (40, 3)), corrupt=((60, 2),), unsynced_cams=(1,),
                       unsynced_offset_s=3e-3, seed=9)
    src = _bundles(cfg, min_valid_cams=2)
    assert any(not b.valid_cam_mask.all() for b in src) and len({b.seq for b in src}) == len(src)
    seq_gaps = set(range(150)) - {b.seq for b in src}
    rec = _recorder(tmp_path / "rec", cfg, queue_len=len(src))     # the burst fits: drops are tested separately
    for b in src:
        assert rec.submit(b)
    summary = rec.close()
    assert summary["bundles_recorded"] == len(src) and summary["bundles_dropped_writer_queue_full"] == 0
    assert summary["bytes_written"] == len(src) * 4 * 31 * 41
    rp = RawReplay(tmp_path / "rec")
    got = list(rp.bundles())
    assert len(got) == len(src) == len(rp) and all(_same(a, b) for a, b in zip(src, got))
    for b in got:
        b.validate()
        assert not b.images.flags.writeable
    assert seq_gaps == set(range(150)) - {b.seq for b in got}     # gaps (dropped slots) preserved, nothing invented
    raw = (tmp_path / "rec" / raw_file_name("SIM00")).stat().st_size
    assert raw == len(src) * 31 * 41                                # fixed frame size, one frame per bundle


def test_meta_and_index_format(tmp_path):
    cfg = SimRigConfig(n_frames=5, image_shape=(4, 5))
    src = _bundles(cfg)
    rec = _recorder(tmp_path / "r", cfg)
    meta0 = json.loads((tmp_path / "r" / META_FILE).read_text())
    assert meta0["status"] == "recording" and meta0["counters"] is None
    for b in src:
        rec.submit(b)
    rec.close()
    meta = json.loads((tmp_path / "r" / META_FILE).read_text())
    assert meta["format"] == FORMAT_NAME and meta["format_version"] == 1 and meta["status"] == "closed"
    assert meta["camera_serials"] == list(cfg.camera_serials) and meta["frame_bytes"] == 20
    assert (meta["height"], meta["width"], meta["channels"]) == (4, 5, 1) and meta["binning"] == 2
    assert meta["calibration"] == {"asset": "calib_rig_bin2", "sha256": "ab" * 32}
    assert meta["software"]["package"] == "g1_teleop" and meta["counters"]["bundles_recorded"] == 5
    lines = [json.loads(x) for x in (tmp_path / "r" / INDEX_FILE).read_text().splitlines()]
    assert [d["seq"] for d in lines] == [0, 1, 2, 3, 4] and [d["k"] for d in lines] == [0, 1, 2, 3, 4]
    assert lines[3]["offsets"] == [60] * 4 and lines[3]["valid"] == [True] * 4
    with pytest.raises(FileExistsError):                             # never overwrites a recording
        _recorder(tmp_path / "r", cfg)


def test_writer_queue_drops_are_written_and_replay_skips_them(tmp_path):
    cfg = SimRigConfig(n_frames=8, image_shape=(4, 5))
    src = _bundles(cfg)
    rec = _recorder(tmp_path / "d", cfg, queue_len=3, start=False)   # writer not started: the queue fills
    accepted = [rec.submit(b) for b in src]
    assert accepted == [True] * 3 + [False] * 5
    summary = rec.close()                                           # starts the writer, drains, finalises
    assert summary["bundles_recorded"] == 3 and summary["bundles_dropped_writer_queue_full"] == 5
    lines = [json.loads(x) for x in (tmp_path / "d" / INDEX_FILE).read_text().splitlines()]
    assert [d["seq"] for d in lines] == list(range(8))                # markers in seq order
    assert [d.get("dropped") for d in lines[3:]] == ["writer_queue_full"] * 5
    rp = RawReplay(tmp_path / "d")
    assert [b.seq for b in rp.bundles()] == [0, 1, 2] and rp.dropped_seqs == [3, 4, 5, 6, 7]
    assert json.loads((tmp_path / "d" / META_FILE).read_text())["counters"]["bundles_dropped_writer_queue_full"] == 5
    with pytest.raises(RecorderError):
        rec.submit(src[0])                                          # closed


def test_format_mismatch_is_recorded_as_a_drop(tmp_path):
    cfg = SimRigConfig(n_frames=3, image_shape=(4, 5))
    src = _bundles(cfg)
    other = _bundles(SimRigConfig(n_frames=3, image_shape=(4, 6)))
    rec = _recorder(tmp_path / "m", cfg)
    rec.submit(src[0])
    rec.submit(other[1])
    rec.submit(src[2])
    s = rec.close()
    assert s["bundles_recorded"] == 2 and s["bundles_dropped_format_mismatch"] == 1
    rp = RawReplay(tmp_path / "m")
    assert [b.seq for b in rp.bundles()] == [0, 2] and rp.dropped[0]["dropped"] == "format_mismatch"


def test_replay_order_slicing_timestamps_and_restamp(tmp_path):
    cfg = SimRigConfig(n_frames=20, image_shape=(4, 5), host_jitter_s=1e-3)
    src = _bundles(cfg)
    rec = _recorder(tmp_path / "o", cfg)
    for b in src:
        rec.submit(b)
    rec.close()
    rp = RawReplay(tmp_path / "o")
    got = list(rp.bundles(start=5, stop=9))
    assert [b.seq for b in got] == [5, 6, 7, 8]
    assert [b.t_capture_s for b in got] == [b.t_capture_s for b in src[5:9]]
    assert [b.t_host_rx_s for b in got] == [b.t_host_rx_s for b in src[5:9]]
    restamped = list(rp.bundles(stop=2, restamp_host_time=True))
    assert all(b.t_host_rx_s != a.t_host_rx_s for a, b in zip(src, restamped))      # replay host time instead


def test_realtime_pacing_follows_device_time(tmp_path):
    cfg = SimRigConfig(n_frames=13, image_shape=(4, 5))
    src = _bundles(cfg)
    rec = _recorder(tmp_path / "p", cfg)
    for b in src:
        rec.submit(b)
    rec.close()
    rp = RawReplay(tmp_path / "p")
    expected = (src[-1].t_capture_s - src[0].t_capture_s)          # 0.2 s at 60 Hz
    t0 = time.perf_counter()
    n = sum(1 for _ in rp.bundles(realtime=True))
    elapsed = time.perf_counter() - t0
    assert n == 13 and elapsed >= 0.9 * expected                     # loose: shared machine, no upper bound tight
    t0 = time.perf_counter()
    sum(1 for _ in rp.bundles(realtime=True, speed=4.0))
    assert time.perf_counter() - t0 >= 0.9 * expected / 4.0
    with pytest.raises(ValueError):
        next(rp.bundles(speed=0.0))


def test_truncated_raw_file_and_broken_index_line(tmp_path):
    cfg = SimRigConfig(n_frames=6, image_shape=(4, 5))
    src = _bundles(cfg)
    rec = _recorder(tmp_path / "t", cfg)
    for b in src:
        rec.submit(b)
    rec.close()
    raw = tmp_path / "t" / raw_file_name("SIM02")
    raw.write_bytes(raw.read_bytes()[:-7])                          # crash: last frame incomplete
    with open(tmp_path / "t" / INDEX_FILE, "a", encoding="utf-8") as f:
        f.write('{"seq": 99, "k": 6, "t_capture')                   # crash: half-written line
    rp = RawReplay(tmp_path / "t")
    assert rp.stats["truncated_bundles"] == 1 and rp.stats["bad_lines"] == 1
    got = list(rp.bundles())
    assert [b.seq for b in got] == [0, 1, 2, 3, 4] and all(_same(a, b) for a, b in zip(src, got))


def test_bgr8_round_trip(tmp_path):
    cfg = SimRigConfig(n_frames=6, pixel_format="BGR8", image_shape=(5, 7, 3), drops=((2, 1),))
    src = _bundles(cfg, min_valid_cams=3)
    rec = _recorder(tmp_path / "c", cfg)
    for b in src:
        rec.submit(b)
    rec.close()
    got = list(RawReplay(tmp_path / "c").bundles())
    assert len(got) == 6 and all(_same(a, b) for a, b in zip(src, got))
    assert got[2].valid_cam_mask.tolist() == [True, False, True, True]


def test_rejects_bad_configuration(tmp_path):
    with pytest.raises(ValueError):
        RawRecorder(tmp_path / "x", camera_serials=("a",), pixel_format="BGR8", image_shape=(4, 5), fps=60,
                    exposure_us=1.0)
    with pytest.raises(ValueError):
        RawRecorder(tmp_path / "y", camera_serials=("a/b",), pixel_format="Mono8", image_shape=(4, 5), fps=60,
                    exposure_us=1.0)
    (tmp_path / "z").mkdir()
    (tmp_path / "z" / META_FILE).write_text(json.dumps({"format": "other"}))
    with pytest.raises(ValueError):
        RawReplay(tmp_path / "z")
