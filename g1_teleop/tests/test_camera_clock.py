"""camera_rig.clock: lower-envelope device -> host mapping under synthetic jitter, drift, outliers and clock steps;
latch clock (pure numpy: vision and robot runtimes). All data are synthetic."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g1_teleop.camera_rig.clock import ClockMapper, ClockMapperConfig, LatchClock, LatchClockConfig

FPS = 60.0
D_MIN = 0.0045          # constant minimum delay: not observable, part of the envelope


def _pairs(*, seconds, drift_ppm=50.0, jitter_s=2e-3, dist="uniform", seed=0, t0=5000.0, h0=123.0,
           stalls=40, low_outliers=5, drift2_ppm=None):
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    t = t0 + np.arange(n) / FPS
    rate = np.full(n, 1.0 + drift_ppm * 1e-6)
    if drift2_ppm is not None:
        rate[n // 2:] = 1.0 + drift2_ppm * 1e-6
    host_true = h0 + np.concatenate([[0.0], np.cumsum(np.diff(t) * rate[1:])])
    jit = rng.uniform(0.0, jitter_s, n) if dist == "uniform" else rng.exponential(jitter_s, n)
    h = host_true + D_MIN + jit
    if stalls:
        idx = rng.choice(n, stalls, replace=False)
        h[idx] += rng.uniform(0.02, 0.3, stalls)                      # stalls: large positive delays
    if low_outliers:
        idx = rng.choice(np.arange(10 * int(FPS), n), low_outliers, replace=False)
        h[idx] -= 5e-3                                                 # impossible: negative delay
    return t, h, host_true + D_MIN


@pytest.mark.parametrize("dist", ["uniform", "exponential"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_error_below_0p2_ms_with_2ms_jitter_drift_and_outliers(dist, seed):
    t, h, env = _pairs(seconds=120.0, dist=dist, seed=seed)
    m = ClockMapper()
    err_newest = []
    for k in range(t.size):
        m.update(t[k], h[k])
        if k >= 3 * FPS:                                   # after min_span_s (2 s) + one block
            assert m.slope_estimated
            err_newest.append(m.to_host(t[k]) - env[k])
    err_newest = np.abs(np.array(err_newest))
    assert err_newest.max() < 2e-4, err_newest.max()
    win = slice(t.size - int(30 * FPS), t.size)            # the whole current window, vectorised query
    assert np.max(np.abs(m.to_host(t[win]) - env[win])) < 2e-4
    st = m.stats()
    assert abs(st["drift_ppm"] - 50.0) < 5.0
    assert st["n_rejected_low"] <= 5 and st["n_resets"] == 0
    assert st["excess_delay_ms"]["p50"] > 0.0 and st["excess_delay_ms"]["max"] >= 20.0   # the stalls are seen


def test_drift_change_is_tracked_within_the_window():
    t, h, env = _pairs(seconds=180.0, drift_ppm=50.0, drift2_ppm=-30.0, seed=4)
    m = ClockMapper()
    errs = []
    for k in range(t.size):
        m.update(t[k], h[k])
        if k >= 3 * FPS:
            errs.append(abs(m.to_host(t[k]) - env[k]))
    assert max(errs) < 2e-4
    assert abs(m.stats()["drift_ppm"] - (-30.0)) < 5.0


def test_forward_clock_step_resets_and_recovers():
    t, h, env = _pairs(seconds=60.0, stalls=0, low_outliers=0, seed=5)
    n = t.size
    t = t.copy()
    t[n // 2:] += 0.5                                       # PTP step: device time jumps 0.5 s forward
    env = env.copy()
    m = ClockMapper()
    for k in range(n):
        m.update(t[k], h[k])
    st = m.stats()
    assert st["n_resets"] == 1 and st["n_rejected_low"] > 0
    # after the reset the new mapping (device time 0.5 s ahead) is learnt
    assert abs(m.to_host(t[-1]) - env[-1]) < 2e-4


def test_unknown_is_nan_and_invalid_input_is_counted():
    m = ClockMapper()
    assert math.isnan(m.to_host(1.0)) and math.isnan(m.to_dev(1.0)) and not m.valid
    assert np.all(np.isnan(m.to_host(np.array([1.0, 2.0]))))
    assert m.update(float("nan"), 1.0) is False and m.update(1.0, float("inf")) is False
    assert m.stats()["n_invalid"] == 2
    m.update(10.0, 20.0)
    assert m.valid and not m.slope_estimated and m.to_host(10.0) == pytest.approx(20.0)


def test_inverse_and_reset():
    t, h, env = _pairs(seconds=20.0, stalls=0, low_outliers=0, seed=6)
    m = ClockMapper()
    for a, b in zip(t, h):
        m.update(a, b)
    q = t[::97]
    assert np.allclose(m.to_dev(m.to_host(q)), q, atol=1e-9)
    assert m.excess_delay_s(t[-1], h[-1]) >= -2e-4
    m.reset()
    assert not m.valid and m.stats()["n_resets"] == 1 and m.stats()["n_updates"] == t.size


def test_config_validation():
    with pytest.raises(ValueError):
        ClockMapperConfig(block_s=0.0)
    with pytest.raises(ValueError):
        ClockMapperConfig(window_s=1.0, min_span_s=2.0)
    cfg = ClockMapperConfig.from_dict({"window_s": 20.0, "unknown_key": 1})
    assert cfg.window_s == 20.0
    with pytest.raises(ValueError):
        LatchClockConfig(window=1)


def test_latch_clock_offset_and_drift_with_round_trip_jitter():
    rng = np.random.default_rng(8)
    drift = 30e-6
    lc = LatchClock()
    t_dev = 2.0e3 + np.arange(60) * 1.0                    # one latch per second
    host_true = 77.0 + (t_dev - t_dev[0]) * (1.0 + drift)
    for k in range(t_dev.size):
        rtt = rng.uniform(2e-4, 8e-4) if k % 10 else 0.02    # every 10th latch hit by a 20 ms stall
        before = host_true[k] - rtt * rng.uniform(0.3, 0.7)
        assert lc.add(t_dev[k], before, before + rtt)
    assert abs(lc.to_host(t_dev[-1]) - host_true[-1]) < 1e-4
    assert abs(lc.to_dev(host_true[30]) - t_dev[30]) < 1e-4
    assert abs(lc.stats()["drift_ppm"] - 30.0) < 3.0
    assert lc.add(1.0, 2.0, 1.0) is False                  # after < before
    assert math.isnan(LatchClock().to_host(1.0))


def test_configured_drift_limit_tracks_ptp_slew_above_500_ppm():
    from g1_teleop.camera_rig.capture import load_capture_config
    cfg = load_capture_config()
    assert cfg.latch.max_drift_ppm >= 2000.0 and cfg.clock.max_drift_ppm >= 2000.0
    lc = LatchClock(cfg.latch)
    drift = -1500e-6
    t_dev = 100.0 + np.arange(20) * 1.0
    host_true = 500.0 + (t_dev - t_dev[0]) * (1.0 + drift)
    for k in range(t_dev.size):
        assert lc.add(t_dev[k], host_true[k] - 5e-4, host_true[k] + 5e-4)
    assert abs(lc.to_host(t_dev[-1]) - host_true[-1]) < 2e-4
    assert abs(lc.stats()["drift_ppm"] - (-1500.0)) < 50.0
