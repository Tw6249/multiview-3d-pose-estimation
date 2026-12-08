"""g1_teleop.eval.gait on synthetic series with known answers (no simulator, no assets)."""
from __future__ import annotations

import numpy as np
import pytest

from g1_teleop.eval.gait import air_from_height, gait_fidelity, match_liftoffs, swing_intervals


def _air(n: int, runs) -> np.ndarray:
    a = np.zeros(n, dtype=bool)
    for k0, k1 in runs:
        a[k0:k1] = True
    return a


def test_swing_intervals_drop_one_tick_blips_and_edge_runs():
    air = _air(60, [(0, 5), (10, 11), (20, 30), (55, 60)])
    assert swing_intervals(air) == [(20, 30)]
    assert swing_intervals(air, min_ticks=1) == [(10, 11), (20, 30)]
    with pytest.raises(ValueError):
        swing_intervals(np.zeros((3, 2), dtype=bool))


def test_air_from_height_uses_standing_level():
    z = np.full(100, 0.04)
    z[40:50] = 0.10
    air = air_from_height(z)
    assert air[40:50].all() and air.sum() == 10
    assert not air_from_height(z, eval_mask=np.zeros(100, dtype=bool)).any()


def test_match_is_one_to_one_and_respects_the_lag():
    ref = [(100, 120)]
    phys = [(112, 130), (131, 135)]                      # the step, then a bounce: only one may use the reference swing
    extra, missed = match_liftoffs(ref, phys, lag_ticks=12, tol_ticks=10)
    assert extra == [1] and missed == 0
    extra, missed = match_liftoffs(ref, [(200, 220)], lag_ticks=12, tol_ticks=10)
    assert extra == [0] and missed == 1


def test_gait_fidelity_counts_shuffles_extras_and_misses():
    n, dt = 1000, 0.02
    ref = np.stack([_air(n, [(100, 120), (300, 320), (700, 720)]), _air(n, [(200, 220)])], axis=1)
    phys = np.stack([
        _air(n, [(112, 132), (140, 144), (312, 330), (500, 503)]),   # step, bounce (extra, short), step, shuffle
        _air(n, [(212, 232)]),
    ], axis=1)
    g = gait_fidelity(ref, phys, dt, lag_s=0.24)
    assert g["ref_swings"] == 4 and g["liftoffs"] == 5
    assert g["short_liftoffs"] == 2 and g["extra_liftoffs"] == 2 and g["extra_short_liftoffs"] == 2
    assert g["missed_ref_swings"] == 1                                 # the reference swing at tick 700
    assert g["eval_s"] == pytest.approx(20.0)
    assert g["liftoffs_per_min"] == pytest.approx(15.0)
    # a faithful follower: nothing extra, nothing missed
    same = gait_fidelity(ref, np.roll(ref, 12, axis=0), dt, lag_s=0.24)
    assert same["extra_liftoffs"] == 0 and same["missed_ref_swings"] == 0 and same["short_liftoffs"] == 0


def test_gait_fidelity_rejects_bad_input():
    ok = np.zeros((10, 2), dtype=bool)
    with pytest.raises(ValueError):
        gait_fidelity(np.zeros((10, 3), dtype=bool), np.zeros((10, 3), dtype=bool), 0.02)
    with pytest.raises(ValueError):
        gait_fidelity(ok, ok, 0.0)
    with pytest.raises(ValueError):
        gait_fidelity(ok, ok, 0.02, eval_mask=np.ones(5, dtype=bool))
