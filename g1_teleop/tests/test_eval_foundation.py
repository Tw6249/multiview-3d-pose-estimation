"""Evaluation metrics and dataset loaders over the existing recorded material."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g1_teleop.eval import metrics
from g1_teleop.eval.datasets import iter_live_frame_log, load_replay_refs, references_from_q36

from .conftest import require_asset


def test_latency_summary():
    s = metrics.latency_summary([1.0, 2.0, 3.0, np.nan])
    assert s["n"] == 3 and math.isclose(s["p50"], 2.0) and s["max"] == 3.0
    assert metrics.latency_summary([])["n"] == 0


def test_rms_above_cutoff_separates_motion_from_jitter():
    pytest.importorskip("scipy.signal")
    fs = 30.0
    t = np.arange(0, 20, 1 / fs)
    slow = 0.5 * np.sin(2 * np.pi * 0.8 * t)
    jitter = 0.02 * np.sin(2 * np.pi * 9.0 * t)
    assert metrics.rms_above_cutoff(slow, fs) < 2e-3
    assert math.isclose(metrics.rms_above_cutoff(slow + jitter, fs), 0.02 / math.sqrt(2), rel_tol=0.1)
    with pytest.raises(ValueError):
        metrics.rms_above_cutoff(np.r_[slow[:-1], np.nan], fs)


def test_band_rms_jump_and_reversal():
    fs = 50.0
    t = np.arange(0, 10, 1 / fs)
    x = 0.1 * np.sin(2 * np.pi * 3.0 * t)
    assert math.isclose(metrics.band_rms(x, fs, 2.0, 5.0), 0.1 / math.sqrt(2), rel_tol=0.1)
    zig = np.tile([0.0, 0.1], 50)
    assert metrics.reversal_fraction(zig, 0.05) > 0.95
    assert metrics.frame_jump_p99(zig) == pytest.approx(0.1)


def test_best_lag_recovers_a_pure_delay():
    fs = 50.0
    t = np.arange(0, 6, 1 / fs)
    ref = np.sin(2 * np.pi * 0.5 * t)
    out = np.r_[np.zeros(5), ref[:-5]]          # 5 samples = 0.1 s late
    lag, rmse = metrics.best_lag(ref, out, fs, max_lag_s=0.3)
    assert math.isclose(lag, 0.1) and rmse < 1e-9


def test_resample_zoh_is_causal():
    out = metrics.resample_zoh([0.0, 1.0, 2.0], [[0.0], [10.0], [20.0]], [-0.5, 0.0, 0.99, 1.0, 5.0])
    assert np.isnan(out[0, 0]) and out[1, 0] == 0.0 and out[2, 0] == 0.0 and out[3, 0] == 10.0 and out[4, 0] == 20.0


def test_live_frame_log_loader_yields_valid_skeletons():
    require_asset("live_frames_dqzero")
    stats = {}
    frames = list(iter_live_frame_log("live_frames_dqzero", start=8000, stop=8600, stats=stats))
    assert len(frames) + stats["bad_lines"] == 600
    for fr in frames:
        fr.skeleton.validate()
        assert fr.logged_reference_q36.shape == (36,)
    states = {fr.skeleton.tracking_state for fr in frames}
    assert states <= {"OK", "DEGRADED", "LOST"}
    t = np.array([fr.skeleton.t_capture_s for fr in frames])
    assert np.all(np.diff(t) > 0)


def test_replay_refs_loader_and_reference_conversion():
    require_asset("replay_refs_raw")
    segs = load_replay_refs("replay_refs_raw")
    assert set(segs) == {"pt3299", "pt18265", "dz8011"}
    t, q = segs["pt3299"]
    refs = references_from_q36(t[:50], q[:50])
    for r in refs:
        r.validate()
    assert refs[0].status == "tracking" and np.all(refs[0].joint_vel_rad_s == 0.0)
