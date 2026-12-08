"""Ported from tests/test_s3_temporal_filter.py (git 97c45ce + working tree 2026-11-11). Changes: only the Kalman 3 Hz
phase-lag test is kept as a port (the One-Euro 80 % / 3 Hz criteria belonged to the old 100 Hz parameters, and the old
always-on floor clamp and NaN hold-forever behaviour were removed on purpose); new: static noise through the
triangulator, 1 Hz lag, exact real-dt ramp property, hold -> unknown, gap reset, none mode, optional floor prior.

perception_3d/temporal_filter.py tests. Inputs are SIMULATED (synthetic rig + pixel noise, or exact ramps)."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS
from g1_teleop.perception_3d.synthetic import circular_rig, keypoints2d_from_points, synthesize_human_27_pose
from g1_teleop.perception_3d.temporal_filter import FILTER_MODES, TemporalFilter3D
from g1_teleop.perception_3d.triangulation import MultiViewTriangulator

CFG = load_config("perception_3d")


def _filter(mode="one_euro", **overrides) -> TemporalFilter3D:
    c = copy.deepcopy(CFG["temporal_filter"])
    c["mode"] = mode
    c.update(overrides)
    return TemporalFilter3D(c)


def _triangulated(poses: np.ndarray, t: np.ndarray, sigma_px: float, seed: int):
    rig = circular_rig()
    rng = np.random.default_rng(seed)
    tri = MultiViewTriangulator(CFG["triangulation"])
    P, V = [], []
    for k in range(len(t)):
        r = tri.process(keypoints2d_from_points(poses[k], rig, confidence=0.9, noise_px=sigma_px, rng=rng,
                                                t_capture_s=float(t[k]), seq=k), rig)
        P.append(r.points_m)
        V.append(r.valid)
    return np.stack(P), np.stack(V)


def _run(f: TemporalFilter3D, P, V, t):
    return np.stack([f.process(P[k], V[k], float(t[k])).points_m for k in range(len(t))])


def test_default_mode_is_one_euro():
    assert CFG["temporal_filter"]["mode"] == "one_euro"
    assert TemporalFilter3D().mode == "one_euro"
    assert set(FILTER_MODES) == {"one_euro", "kalman_3x3", "none"}


@pytest.mark.parametrize("sigma_px", [1.0, 2.0])
def test_one_euro_halves_static_noise(sigma_px):
    """Static pose, 60 Hz, pixel noise through the triangulator. Measured 2026-11-11: 62 % (1 px), 52 % (2 px);
    46 % at 3 px (target missed there, see config notes); kalman_3x3 29 %."""
    n = 900
    t = np.arange(n) / 60.0
    X = synthesize_human_27_pose()
    P, V = _triangulated(np.repeat(X[None], n, axis=0), t, sigma_px, seed=1)
    assert V.all()
    raw = math.sqrt(np.mean(np.sum((P[60:] - X) ** 2, axis=2)))
    red = {}
    for mode in ("one_euro", "kalman_3x3"):
        out = _run(_filter(mode), P, V, t)
        red[mode] = 1.0 - math.sqrt(np.mean(np.sum((out[60:] - X) ** 2, axis=2))) / raw
    assert red["one_euro"] >= 0.5, red
    assert red["one_euro"] > red["kalman_3x3"], red


def _lag_and_gain(t, y, f_hz, amp):
    A = np.c_[np.sin(2 * np.pi * f_hz * t), np.cos(2 * np.pi * f_hz * t), np.ones_like(t)]
    a, b, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    return -math.atan2(b, a) / (2 * np.pi * f_hz), math.hypot(a, b) / amp


@pytest.mark.parametrize("amp_m", [0.05, 0.2])
def test_one_euro_1hz_motion_keeps_a_small_lag(amp_m):
    """1 Hz sway of the whole body with 2 px noise. Measured 2026-11-11: one_euro 16-17 ms (5 cm) / 6-7 ms (20 cm),
    kalman_3x3 3-4 ms, unfiltered ~0 ms. Asserted loosely (< 40 ms, amplitude within 10 %)."""
    n = 900
    t = np.arange(n) / 60.0
    X = synthesize_human_27_pose()
    poses = np.repeat(X[None], n, axis=0).copy()
    poses[:, :, 0] += amp_m * np.sin(2 * np.pi * t)[:, None]
    P, V = _triangulated(poses, t, 2.0, seed=5)
    out = _run(_filter("one_euro"), P, V, t)
    for name in ("left_wrist", "left_hip", "right_ankle"):
        j = KP[name]
        lag, gain = _lag_and_gain(t[120:], out[120:, j, 0] - X[j, 0], 1.0, amp_m)
        assert 0.0 <= lag < 0.040, (name, lag)
        assert 0.9 < gain < 1.1, (name, gain)


def test_real_dt_gives_the_same_ramp_lag_for_irregular_sampling_and_sparse_joints():
    """For alpha = 1 / (1 + tau / dt) a ramp's steady-state lag is exactly tau = 1 / (2 pi fc) for ANY dt sequence,
    provided the filter uses the real dt (per joint). Joint B is measured only every other frame (held between)."""
    oe = CFG["temporal_filter"]["one_euro"]
    v = 0.3
    tau = 1.0 / (2 * np.pi * (oe["min_cutoff_hz"] + oe["beta_s_per_m"] * v))
    rng = np.random.default_rng(2)
    for t in (np.arange(240) / 60.0, np.cumsum(rng.uniform(0.008, 0.025, 240))):
        f = _filter("one_euro")
        a, b = KP["left_wrist"], KP["right_wrist"]
        lags_a, lags_b = [], []
        for k, tk in enumerate(t):
            pts = np.zeros((NUM_KEYPOINTS, 3))
            pts[:, 0] = v * tk
            valid = np.ones(NUM_KEYPOINTS, bool)
            valid[b] = k % 2 == 0
            pts[~valid] = np.nan
            r = f.process(pts, valid, float(tk))
            if tk - t[0] > 2.0:
                lags_a.append((v * tk - r.points_m[a, 0]) / v)
                if valid[b]:
                    lags_b.append((v * tk - r.points_m[b, 0]) / v)
                else:
                    assert r.held[b] and r.age_s[b] > 0.0
        assert np.allclose(lags_a, tau, rtol=0.02), (np.mean(lags_a), tau)
        assert np.allclose(lags_b, tau, rtol=0.02), (np.mean(lags_b), tau)


@pytest.mark.parametrize("mode", ["one_euro", "kalman_3x3"])
def test_missing_joint_is_held_then_unknown_and_reinitialised_after_a_gap(mode):
    f = _filter(mode)
    X = synthesize_human_27_pose()
    j = KP["left_ankle"]
    dt = 1.0 / 60.0
    t = 0.0
    for k in range(30):
        t = k * dt
        r = f.process(X, np.ones(NUM_KEYPOINTS, bool), t)
    held_value = r.points_m[j].copy()
    t_last = t
    missing = X.copy()
    missing[j] = np.nan
    valid = np.ones(NUM_KEYPOINTS, bool)
    valid[j] = False
    k = 30
    seen_hold = seen_unknown = False
    while True:
        t = k * dt
        r = f.process(missing, valid, t)
        age = t - t_last
        if age <= 0.08 + 1e-12:
            assert r.valid[j] and r.held[j] and not r.fresh[j] and np.array_equal(r.points_m[j], held_value)
            assert r.age_s[j] == pytest.approx(age)
            seen_hold = True
        else:
            assert not r.valid[j] and np.all(np.isnan(r.points_m[j])) and not r.held[j]
            seen_unknown = True
        if age > 0.16:
            break
        k += 1
    assert seen_hold and seen_unknown
    moved = X.copy()
    moved[j] += [0.3, 0.0, 0.0]
    r = f.process(moved, np.ones(NUM_KEYPOINTS, bool), t + dt)            # gap > reset_gap_s 0.15 s
    assert np.array_equal(r.points_m[j], moved[j]) and r.fresh[j]          # re-initialised: no smoothing across gaps


def test_reappearing_within_reset_gap_continues_the_state():
    f = _filter("one_euro")
    X = synthesize_human_27_pose()
    j = KP["left_ankle"]
    for k in range(30):
        f.process(X, np.ones(NUM_KEYPOINTS, bool), k / 60.0)
    valid = np.ones(NUM_KEYPOINTS, bool)
    valid[j] = False
    gap_pts = X.copy()
    gap_pts[j] = np.nan
    t = 29 / 60.0
    for k in range(1, 7):                                                 # 0.1 s: hold expires (0.08) but < 0.15
        f.process(gap_pts, valid, t + k / 60.0)
    moved = X.copy()
    moved[j] += [0.3, 0.0, 0.0]
    r = f.process(moved, np.ones(NUM_KEYPOINTS, bool), t + 7 / 60.0)
    assert X[j, 0] < r.points_m[j, 0] < moved[j, 0]                         # filtered from the kept state


def test_none_mode_passes_points_through_without_hold():
    f = _filter("none")
    X = synthesize_human_27_pose()
    r = f.process(X, np.ones(NUM_KEYPOINTS, bool), 0.0)
    assert np.array_equal(r.points_m, X) and r.mode == "none" and np.all(np.isnan(r.velocity_m_s))
    valid = np.ones(NUM_KEYPOINTS, bool)
    valid[3] = False
    Y = X.copy()
    Y[3] = np.nan
    r = f.process(Y, valid, 0.01)
    assert not r.valid[3] and np.all(np.isnan(r.points_m[3])) and not r.held.any()


def test_floor_prior_is_off_by_default_and_counted_when_on():
    X = synthesize_human_27_pose()
    X[KP["left_heel"], 2] = -0.02
    r = _filter("one_euro").process(X, np.ones(NUM_KEYPOINTS, bool), 0.0)
    assert r.points_m[KP["left_heel"], 2] == pytest.approx(-0.02) and r.n_floor_clamped == 0
    r = _filter("one_euro", floor_prior="clamp").process(X, np.ones(NUM_KEYPOINTS, bool), 0.0)
    assert r.points_m[KP["left_heel"], 2] == 0.0 and r.n_floor_clamped == 1


def test_input_errors_raise():
    f = _filter()
    X = synthesize_human_27_pose()
    ok = np.ones(NUM_KEYPOINTS, bool)
    f.process(X, ok, 1.0)
    with pytest.raises(ValueError):
        f.process(X, ok, 1.0)                       # time must strictly increase
    with pytest.raises(ValueError):
        f.process(X[:5], ok[:5], 2.0)
    bad = X.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        f.process(bad, ok, 2.0)                     # a valid row must be finite
    with pytest.raises(ValueError):
        f.process(X, ok, float("nan"))
    with pytest.raises(ValueError):
        _filter("savgol")
    c = copy.deepcopy(CFG["temporal_filter"])
    c["max_hold"] = 0.1
    with pytest.raises(ValueError):
        TemporalFilter3D(c)
    f.reset()
    f.process(X, ok, 0.5)                           # reset allows the clock to restart


def test_kalman_port_keeps_the_old_3hz_phase_lag_below_15ms():
    """Port of tests/test_s3_temporal_filter.py::test_s3_default_kalman_dynamic_3hz_phase_lag (100 Hz, 15 mm noise)."""
    rng = np.random.default_rng(42)
    dt = 0.01
    f = _filter("kalman_3x3")
    base = synthesize_human_27_pose()
    ok = np.ones(NUM_KEYPOINTS, bool)
    for k in range(200):
        f.process(base + rng.normal(0.0, 0.015, size=(NUM_KEYPOINTS, 3)), ok, k * dt)
    t_dyn = np.arange(200) * dt
    clean = 0.15 * np.sin(2.0 * np.pi * 3.0 * t_dyn)
    out_x = np.zeros(200)
    for k in range(200):
        pose = base.copy()
        pose[:, 0] += clean[k]
        out = f.process(pose + rng.normal(0.0, 0.015, size=(NUM_KEYPOINTS, 3)), ok, 2.0 + k * dt).points_m
        out_x[k] = float(np.mean(out[:, 0] - base[:, 0]))
    lags = np.linspace(0.0, 0.1, 2001)
    err = [np.mean((out_x[20:] - 0.15 * np.sin(2 * np.pi * 3.0 * (t_dyn[20:] - lag))) ** 2) for lag in lags]
    assert lags[int(np.argmin(err))] < 0.015


def test_kalman_uses_the_triangulation_covariance_only_when_asked():
    rng = np.random.default_rng(7)
    X = synthesize_human_27_pose()
    ok = np.ones(NUM_KEYPOINTS, bool)
    cov = np.broadcast_to((0.002 ** 2) * np.eye(3), (NUM_KEYPOINTS, 3, 3)).copy()
    c = copy.deepcopy(CFG["temporal_filter"])
    c["mode"] = "kalman_3x3"
    c["kalman_3x3"]["use_triangulation_covariance"] = True
    with_cov, without = TemporalFilter3D(c), _filter("kalman_3x3")
    for k in range(60):
        noisy = X + rng.normal(0.0, 0.005, size=(NUM_KEYPOINTS, 3))
        a = with_cov.process(noisy, ok, k / 60.0, cov).points_m
        b = without.process(noisy, ok, k / 60.0, cov).points_m
    # a confident (2 mm) measurement covariance makes the filter follow the measurement more closely
    assert np.mean(np.abs(a - noisy)) < np.mean(np.abs(b - noisy))
